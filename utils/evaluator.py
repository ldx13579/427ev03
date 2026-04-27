import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from collections import Counter
import math
import json
import os
from datetime import datetime

EPSILON = 1e-8


class BLEUEvaluator:
    def __init__(self, n_grams: int = 4, smooth: bool = True, epsilon: float = EPSILON):
        self.n_grams = n_grams
        self.smooth = smooth
        self.epsilon = epsilon
        
    def compute_bleu(self, references: List[List[str]], hypotheses: List[List[str]]) -> Dict:
        assert len(references) == len(hypotheses), "Number of references and hypotheses must match"
        
        total_score = 0.0
        n_gram_scores = []
        total_precisions = [0.0] * self.n_grams
        total_denom = [0] * self.n_grams
        total_ref_len = 0
        total_hyp_len = 0
        
        for ref, hyp in zip(references, hypotheses):
            ref_len = len(ref)
            hyp_len = len(hyp)
            
            total_ref_len += ref_len
            total_hyp_len += hyp_len
            
            for n in range(1, self.n_grams + 1):
                precision, denom = self._modified_precision(ref, hyp, n)
                total_precisions[n - 1] += precision
                total_denom[n - 1] += denom
                
        avg_precisions = []
        for n in range(self.n_grams):
            if total_denom[n] > 0:
                avg_precisions.append(total_precisions[n] / total_denom[n])
            else:
                avg_precisions.append(0.0)
                
        bp = self._brevity_penalty(total_ref_len, total_hyp_len)
        
        if self.smooth:
            for i in range(len(avg_precisions)):
                if avg_precisions[i] == 0:
                    avg_precisions[i] = self.epsilon
        
        log_precisions = [math.log(max(p, self.epsilon)) for p in avg_precisions]
        geo_mean = math.exp(sum(log_precisions) / len(log_precisions))
        
        bleu_score = bp * geo_mean
        
        return {
            'bleu': bleu_score,
            'bp': bp,
            'precisions': avg_precisions,
            'hypothesis_length': total_hyp_len,
            'reference_length': total_ref_len
        }
        
    def _modified_precision(self, reference: List[str], hypothesis: List[str], n: int) -> Tuple[float, int]:
        if n > len(hypothesis):
            return 0.0, 0
            
        ref_ngrams = self._get_ngrams(reference, n)
        hyp_ngrams = self._get_ngrams(hypothesis, n)
        
        hyp_count = Counter(hyp_ngrams)
        ref_count = Counter(ref_ngrams)
        
        matches = 0
        for ngram, count in hyp_count.items():
            matches += min(count, ref_count.get(ngram, 0))
            
        total = len(hyp_ngrams)
        
        if total == 0:
            return 0.0, 0
            
        return matches, total
        
    def _get_ngrams(self, text: List[str], n: int) -> List[Tuple]:
        ngrams = []
        for i in range(len(text) - n + 1):
            ngrams.append(tuple(text[i:i + n]))
        return ngrams
        
    def _brevity_penalty(self, ref_len: int, hyp_len: int) -> float:
        if hyp_len == 0:
            return 0.0
        if hyp_len > ref_len:
            return 1.0
        return math.exp(1 - ref_len / hyp_len)


class AlignmentAnalyzer:
    def __init__(self, src_vocab, tgt_vocab):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        
    def _validate_attn_shape(self, attn_tensor: torch.Tensor) -> Tuple[bool, Dict]:
        if attn_tensor is None:
            return False, {'error': 'Attention tensor is None'}
            
        ndim = attn_tensor.ndim
        if ndim != 4:
            return False, {
                'error': f'Expected 4D attention tensor, got {ndim}D',
                'shape': list(attn_tensor.shape)
            }
            
        return True, {
            'batch_size': attn_tensor.size(0),
            'num_heads': attn_tensor.size(1),
            'tgt_len': attn_tensor.size(2),
            'src_len': attn_tensor.size(3)
        }
        
    def analyze_alignment(self, cross_attn_weights: List[torch.Tensor],
                          src_tokens: List[str], tgt_tokens: List[str]) -> Dict:
        results = {
            'alignments': [],
            'max_alignment_scores': [],
            'average_alignment_quality': 0.0,
            'long_sentence_alignments': [],
            'skipped_layers': 0,
            'total_layers': len(cross_attn_weights) if cross_attn_weights else 0
        }
        
        if not cross_attn_weights:
            return results
            
        all_scores = []
        
        for layer_idx, layer_attn in enumerate(cross_attn_weights):
            is_valid, shape_info = self._validate_attn_shape(layer_attn)
            
            if not is_valid:
                print(f"Warning: Skipping layer {layer_idx} due to invalid shape: {shape_info}")
                results['skipped_layers'] += 1
                continue
                
            batch_size = shape_info['batch_size']
            num_heads = shape_info['num_heads']
            
            for batch in range(batch_size):
                for head in range(num_heads):
                    try:
                        attn_matrix = layer_attn[batch, head].cpu().numpy()
                        
                        max_indices = attn_matrix.argmax(axis=1)
                        max_scores = attn_matrix.max(axis=1)
                        
                        all_scores.extend(max_scores.tolist())
                        
                        alignment_pairs = []
                        for tgt_pos, src_pos in enumerate(max_indices):
                            if tgt_pos < len(tgt_tokens) and src_pos < len(src_tokens):
                                alignment_pairs.append({
                                    'tgt_token': tgt_tokens[tgt_pos] if tgt_pos < len(tgt_tokens) else '',
                                    'src_token': src_tokens[src_pos] if src_pos < len(src_tokens) else '',
                                    'tgt_position': tgt_pos,
                                    'src_position': int(src_pos),
                                    'attention_score': float(max_scores[tgt_pos])
                                })
                                
                        results['alignments'].append({
                            'layer': layer_idx,
                            'batch': batch,
                            'head': head,
                            'pairs': alignment_pairs
                        })
                        
                        results['max_alignment_scores'].append({
                            'layer': layer_idx,
                            'batch': batch,
                            'head': head,
                            'scores': max_scores.tolist()
                        })
                        
                    except Exception as e:
                        print(f"Warning: Error processing layer {layer_idx}, batch {batch}, head {head}: {e}")
                        continue
                        
        if all_scores:
            results['average_alignment_quality'] = sum(all_scores) / len(all_scores)
            
        return results
        
    def compute_alignment_consistency(self, attn_weights_list: List[torch.Tensor]) -> float:
        if not attn_weights_list:
            return 0.0
            
        if len(attn_weights_list) < 2:
            return 1.0
            
        consistencies = []
        valid_pairs = 0
        
        for layer_idx in range(len(attn_weights_list) - 1):
            current_attn = attn_weights_list[layer_idx]
            next_attn = attn_weights_list[layer_idx + 1]
            
            is_valid_current, _ = self._validate_attn_shape(current_attn)
            is_valid_next, _ = self._validate_attn_shape(next_attn)
            
            if not is_valid_current or not is_valid_next:
                continue
                
            if current_attn.shape != next_attn.shape:
                print(f"Warning: Shape mismatch between layer {layer_idx} and {layer_idx + 1}: "
                      f"{current_attn.shape} vs {next_attn.shape}")
                continue
                
            try:
                current_max = current_attn.argmax(dim=-1)
                next_max = next_attn.argmax(dim=-1)
                
                consistency = (current_max == next_max).float().mean().item()
                consistencies.append(consistency)
                valid_pairs += 1
                
            except Exception as e:
                print(f"Warning: Error computing consistency between layer {layer_idx} and {layer_idx + 1}: {e}")
                continue
                
        if not consistencies:
            return 0.0
            
        return sum(consistencies) / len(consistencies)


class PositionalEncodingComparator:
    def __init__(self, output_dir: str = 'comparison_results'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'positional_encodings': {},
            'comparison_metrics': {}
        }
        
    def add_result(self, encoding_type: str, metrics: Dict):
        self.results['positional_encodings'][encoding_type] = metrics
        
    def compare_encodings(self) -> Dict:
        if len(self.results['positional_encodings']) < 2:
            return {'error': 'Need at least two positional encoding types to compare'}
            
        comparison = {
            'bleu_scores': {},
            'alignment_quality': {},
            'long_sentence_performance': {},
            'training_statistics': {}
        }
        
        for enc_type, metrics in self.results['positional_encodings'].items():
            if 'bleu' in metrics:
                comparison['bleu_scores'][enc_type] = metrics['bleu']
            if 'alignment_quality' in metrics:
                comparison['alignment_quality'][enc_type] = metrics['alignment_quality']
            if 'long_sentence_bleu' in metrics:
                comparison['long_sentence_performance'][enc_type] = metrics['long_sentence_bleu']
            if 'training_loss' in metrics:
                comparison['training_statistics'][enc_type] = {
                    'final_train_loss': metrics['training_loss'].get('final_train_loss'),
                    'final_val_loss': metrics['training_loss'].get('final_val_loss'),
                    'convergence_epoch': metrics['training_loss'].get('convergence_epoch')
                }
                
        comparison['rankings'] = self._generate_rankings(comparison)
        comparison['summary'] = self._generate_summary(comparison)
        
        self.results['comparison_metrics'] = comparison
        self._save_results()
        
        return comparison
        
    def _generate_rankings(self, comparison: Dict) -> Dict:
        rankings = {}
        
        if 'bleu_scores' in comparison and comparison['bleu_scores']:
            bleu_ranking = sorted(
                comparison['bleu_scores'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            rankings['bleu'] = [{'encoding': k, 'score': v, 'rank': i + 1} 
                                for i, (k, v) in enumerate(bleu_ranking)]
                                
        if 'alignment_quality' in comparison and comparison['alignment_quality']:
            align_ranking = sorted(
                comparison['alignment_quality'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            rankings['alignment'] = [{'encoding': k, 'score': v, 'rank': i + 1} 
                                     for i, (k, v) in enumerate(align_ranking)]
                                     
        if 'long_sentence_performance' in comparison and comparison['long_sentence_performance']:
            long_ranking = sorted(
                comparison['long_sentence_performance'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            rankings['long_sentence'] = [{'encoding': k, 'score': v, 'rank': i + 1} 
                                         for i, (k, v) in enumerate(long_ranking)]
                                         
        return rankings
        
    def _generate_summary(self, comparison: Dict) -> str:
        summary_lines = [
            "=" * 60,
            "POSITIONAL ENCODING COMPARISON SUMMARY",
            "=" * 60,
            ""
        ]
        
        if 'bleu_scores' in comparison and comparison['bleu_scores']:
            summary_lines.append("BLEU Scores:")
            for enc_type, score in sorted(comparison['bleu_scores'].items(), 
                                          key=lambda x: x[1], reverse=True):
                summary_lines.append(f"  {enc_type}: {score:.4f}")
            summary_lines.append("")
            
        if 'alignment_quality' in comparison and comparison['alignment_quality']:
            summary_lines.append("Alignment Quality Scores:")
            for enc_type, score in sorted(comparison['alignment_quality'].items(),
                                          key=lambda x: x[1], reverse=True):
                summary_lines.append(f"  {enc_type}: {score:.4f}")
            summary_lines.append("")
            
        if 'long_sentence_performance' in comparison and comparison['long_sentence_performance']:
            summary_lines.append("Long Sentence Performance (BLEU):")
            for enc_type, score in sorted(comparison['long_sentence_performance'].items(),
                                          key=lambda x: x[1], reverse=True):
                summary_lines.append(f"  {enc_type}: {score:.4f}")
            summary_lines.append("")
            
        summary_lines.append("=" * 60)
        
        return "\n".join(summary_lines)
        
    def _save_results(self):
        filename = os.path.join(self.output_dir, f'comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
            
        print(f"Comparison results saved to: {filename}")


class LongSentenceEvaluator:
    def __init__(self, bleu_evaluator: BLEUEvaluator, src_len_threshold: int = 50):
        self.bleu_evaluator = bleu_evaluator
        self.src_len_threshold = src_len_threshold
        
    def evaluate(self, references: List[List[str]], hypotheses: List[List[str]],
                src_lengths: List[int]) -> Dict:
        assert len(references) == len(hypotheses) == len(src_lengths)
        
        long_indices = [i for i, l in enumerate(src_lengths) if l >= self.src_len_threshold]
        short_indices = [i for i, l in enumerate(src_lengths) if l < self.src_len_threshold]
        
        results = {
            'overall': self.bleu_evaluator.compute_bleu(references, hypotheses),
            'long_sentences': {'count': 0, 'bleu': 0.0},
            'short_sentences': {'count': 0, 'bleu': 0.0}
        }
        
        if long_indices:
            long_refs = [references[i] for i in long_indices]
            long_hyps = [hypotheses[i] for i in long_indices]
            results['long_sentences'] = {
                'count': len(long_indices),
                'bleu': self.bleu_evaluator.compute_bleu(long_refs, long_hyps)
            }
            
        if short_indices:
            short_refs = [references[i] for i in short_indices]
            short_hyps = [hypotheses[i] for i in short_indices]
            results['short_sentences'] = {
                'count': len(short_indices),
                'bleu': self.bleu_evaluator.compute_bleu(short_refs, short_hyps)
            }
            
        return results
