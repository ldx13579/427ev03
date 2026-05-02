import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import _LRScheduler
import math
from typing import Dict, Optional, Tuple
import os
import json
from datetime import datetime

try:
    from data.data_loader import TextProcessor
except ImportError:
    import re
    import jieba
    
    class TextProcessor:
        @staticmethod
        def clean_text(text: str) -> str:
            text = text.lower()
            text = re.sub(r'\s+', ' ', text)
            text = text.strip()
            return text
        
        @staticmethod
        def tokenize_chinese(text: str) -> str:
            tokens = jieba.lcut(text)
            return ' '.join(tokens)
        
        @staticmethod
        def tokenize_english(text: str) -> str:
            text = re.sub(r"([.,!?;:'\"()])", r' \1 ', text)
            return ' '.join(text.split())
        
        @staticmethod
        def add_special_tokens(tokens: str, add_sos: bool = True, add_eos: bool = True) -> str:
            result = []
            if add_sos:
                result.append('<sos>')
            result.extend(tokens.split())
            if add_eos:
                result.append('<eos>')
            return ' '.join(result)


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size: int, padding_idx: int, smoothing: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.view(-1, self.vocab_size)
        target = target.view(-1)
        
        true_dist = torch.full_like(pred, self.smoothing / (self.vocab_size - 1))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        
        mask = (target == self.padding_idx)
        true_dist[mask] = 0
        
        log_probs = F.log_softmax(pred, dim=-1)
        loss = -(true_dist * log_probs).sum(dim=-1)
        
        return loss.mean()


class WarmupScheduler(_LRScheduler):
    def __init__(self, optimizer: torch.optim.Optimizer, d_model: int,
                 warmup_steps: int, last_epoch: int = -1):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)
        
    def get_lr(self):
        step = max(1, self._step_count)
        lr = (self.d_model ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        return [lr for _ in self.base_lrs]


class Translator:
    def __init__(self, model: nn.Module, src_vocab, tgt_vocab,
                 device: Optional[torch.device] = None):
        self.model = model
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
    def translate(self, src_text: str, max_len: int = 128,
                  beam_size: int = 1, return_attn: bool = False) -> Dict:
        src_tokens = TextProcessor.tokenize_chinese(src_text)
        src_tokens = TextProcessor.add_special_tokens(src_tokens, add_sos=False)
        
        src_indices = [self.src_vocab[token] for token in src_tokens.split()]
        src_tensor = torch.tensor([src_indices], dtype=torch.long).to(self.device)
        
        src_mask = (src_tensor != self.src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
        
        enc_output, enc_attn_weights = self.model.encode(src_tensor, src_mask)
        
        if beam_size == 1:
            result = self._greedy_decode(enc_output, src_mask, max_len)
        else:
            result = self._beam_decode(enc_output, src_mask, max_len, beam_size)
            
        if return_attn:
            result['enc_attn_weights'] = enc_attn_weights
            
        return result
    
    def _greedy_decode(self, enc_output: torch.Tensor, src_mask: torch.Tensor,
                       max_len: int) -> Dict:
        batch_size = enc_output.size(0)
        
        tgt_indices = [self.tgt_vocab['<sos>']] * batch_size
        tgt_tensor = torch.tensor([tgt_indices], dtype=torch.long).to(self.device)
        
        all_attn_weights = []
        
        for _ in range(max_len - 1):
            tgt_mask = self._generate_square_subsequent_mask(tgt_tensor.size(1)).to(self.device)
            
            with torch.no_grad():
                dec_output, dec_self_attn, dec_cross_attn = self.model.decode(
                    tgt_tensor, enc_output, src_mask, tgt_mask
                )
                output = self.model.generator(dec_output[:, -1, :])
                
            all_attn_weights.append({
                'self_attn': dec_self_attn,
                'cross_attn': dec_cross_attn
            })
            
            next_token = output.argmax(dim=-1).unsqueeze(1)
            tgt_tensor = torch.cat([tgt_tensor, next_token], dim=1)
            
            if next_token.item() == self.tgt_vocab['<eos>']:
                break
                
        translated_tokens = tgt_tensor[0].cpu().tolist()
        translated_words = self.tgt_vocab.indices_to_words(translated_tokens)
        
        if '<eos>' in translated_words:
            translated_words = translated_words[:translated_words.index('<eos>')]
            
        return {
            'translation': ' '.join(translated_words[1:]),
            'tokens': translated_tokens,
            'attn_weights': all_attn_weights
        }
    
    def _beam_decode(self, enc_output: torch.Tensor, src_mask: torch.Tensor,
                     max_len: int, beam_size: int) -> Dict:
        batch_size = enc_output.size(0)
        
        beams = [
            {
                'tokens': [self.tgt_vocab['<sos>']],
                'score': 0.0,
                'ended': False
            }
            for _ in range(beam_size)
        ]
        
        for step in range(max_len - 1):
            new_beams = []
            
            for beam in beams:
                if beam['ended']:
                    new_beams.append(beam)
                    continue
                    
                tgt_tensor = torch.tensor([beam['tokens']], dtype=torch.long).to(self.device)
                tgt_mask = self._generate_square_subsequent_mask(tgt_tensor.size(1)).to(self.device)
                
                with torch.no_grad():
                    dec_output, _, _ = self.model.decode(tgt_tensor, enc_output, src_mask, tgt_mask)
                    output = self.model.generator(dec_output[:, -1, :])
                    
                log_probs = F.log_softmax(output, dim=-1)[0]
                
                top_k_probs, top_k_indices = log_probs.topk(beam_size)
                
                for prob, idx in zip(top_k_probs, top_k_indices):
                    new_beam = {
                        'tokens': beam['tokens'] + [idx.item()],
                        'score': beam['score'] + prob.item(),
                        'ended': (idx.item() == self.tgt_vocab['<eos>'])
                    }
                    new_beams.append(new_beam)
                    
            beams = sorted(new_beams, key=lambda x: x['score'], reverse=True)[:beam_size]
            
            if all(beam['ended'] for beam in beams):
                break
                
        best_beam = beams[0]
        translated_words = self.tgt_vocab.indices_to_words(best_beam['tokens'])
        
        if '<eos>' in translated_words:
            translated_words = translated_words[:translated_words.index('<eos>')]
            
        return {
            'translation': ' '.join(translated_words[1:]),
            'tokens': best_beam['tokens'],
            'score': best_beam['score']
        }
    
    @staticmethod
    def _generate_square_subsequent_mask(sz: int) -> torch.Tensor:
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask.unsqueeze(0).unsqueeze(0)


class Trainer:
    def __init__(self, model: nn.Module, train_loader, val_loader,
                 src_vocab, tgt_vocab, config: Dict,
                 device: Optional[torch.device] = None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model.to(self.device)
        
        self.criterion = LabelSmoothingLoss(
            vocab_size=len(tgt_vocab),
            padding_idx=tgt_vocab['<pad>'],
            smoothing=config.get('label_smoothing', 0.1)
        )
        
        self.optimizer = Adam(
            self.model.parameters(),
            lr=config.get('learning_rate', 0.0001),
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        self.scheduler = WarmupScheduler(
            self.optimizer,
            d_model=config.get('d_model', 512),
            warmup_steps=config.get('warmup_steps', 4000)
        )
        
        self.grad_clip = config.get('grad_clip', 1.0)
        self.log_interval = config.get('log_interval', 100)
        self.eval_interval = config.get('eval_interval', 1000)
        
        self.checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.log_dir = config.get('log_dir', 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            src = batch['src'].to(self.device)
            tgt = batch['tgt'].to(self.device)
            
            src_mask = (src != self.src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
            tgt_mask = self._generate_tgt_mask(tgt)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            self.optimizer.zero_grad()
            
            output = self.model(src, tgt_input, src_mask, tgt_mask)
            logits = output['output']
            
            loss = self.criterion(logits, tgt_output)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % self.log_interval == 0:
                print(f'Epoch {epoch}, Batch {batch_idx + 1}, Loss: {loss.item():.4f}')
                
        avg_loss = total_loss / num_batches
        self.training_history['train_loss'].append(avg_loss)
        
        return avg_loss
    
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                src = batch['src'].to(self.device)
                tgt = batch['tgt'].to(self.device)
                
                src_mask = (src != self.src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
                tgt_mask = self._generate_tgt_mask(tgt)
                
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                
                output = self.model(src, tgt_input, src_mask, tgt_mask)
                logits = output['output']
                
                loss = self.criterion(logits, tgt_output)
                total_loss += loss.item()
                num_batches += 1
                
        avg_loss = total_loss / num_batches
        self.training_history['val_loss'].append(avg_loss)
        
        return avg_loss
    
    def train(self, epochs: int):
        best_val_loss = float('inf')
        patience = self.config.get('early_stopping_patience', 5)
        no_improvement = 0
        
        for epoch in range(1, epochs + 1):
            print(f'\nStarting Epoch {epoch}/{epochs}')
            
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.training_history['learning_rate'].append(current_lr)
            
            print(f'\nEpoch {epoch} Summary:')
            print(f'Train Loss: {train_loss:.4f}')
            print(f'Validation Loss: {val_loss:.4f}')
            print(f'Learning Rate: {current_lr:.6f}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improvement = 0
                self._save_checkpoint(epoch, best_val_loss, is_best=True)
                print(f'New best model saved! Validation Loss: {best_val_loss:.4f}')
            else:
                no_improvement += 1
                print(f'No improvement for {no_improvement} epochs')
                
            self._save_checkpoint(epoch, val_loss, is_best=False)
            self._save_training_history()
            
            if no_improvement >= patience:
                print(f'\nEarly stopping triggered after {patience} epochs without improvement')
                break
                
        print('\nTraining completed!')
        print(f'Best Validation Loss: {best_val_loss:.4f}')
        
    def _generate_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = tgt.shape
        pad_token = self.tgt_vocab['<pad>']
        
        padding_mask = (tgt != pad_token)
        
        tgt_pad_mask = padding_mask.unsqueeze(1).unsqueeze(2)
        
        future_mask = torch.triu(torch.ones(seq_len, seq_len, device=tgt.device), diagonal=1)
        future_mask = (future_mask == 0)
        future_mask = future_mask.unsqueeze(0).unsqueeze(0)
        
        future_mask = future_mask.to(tgt_pad_mask.dtype)
        
        combined_mask = tgt_pad_mask & future_mask
        
        return combined_mask
    
    def _save_checkpoint(self, epoch: int, loss: float, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
            'config': self.config,
            'pos_encoding': self.model.pos_encoding
        }
        
        if is_best:
            filename = os.path.join(self.checkpoint_dir, f'best_model_{self.model.pos_encoding}.pt')
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = os.path.join(self.checkpoint_dir, f'checkpoint_{timestamp}_epoch_{epoch}.pt')
            
        torch.save(checkpoint, filename)
        
    def _save_training_history(self):
        history_file = os.path.join(self.log_dir, f'training_history_{self.model.pos_encoding}.json')
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, indent=2)
            
    def load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")


class CurriculumTrainer(Trainer):
    def __init__(self, model: nn.Module, curriculum_data_manager, val_loader,
                 src_vocab, tgt_vocab, config: Dict,
                 device: Optional[torch.device] = None):
        super().__init__(model, None, val_loader, src_vocab, tgt_vocab, config, device)
        
        self.curriculum_manager = curriculum_data_manager
        self.use_curriculum = True
        
        self.use_syntax_bias = config.get('use_syntax_bias', False)
        
        self.curriculum_stats = {
            'epoch_thresholds': [],
            'samples_per_epoch': []
        }
        
    def train_with_curriculum(self, epochs: int):
        best_val_loss = float('inf')
        patience = self.config.get('early_stopping_patience', 5)
        no_improvement = 0
        
        if self.curriculum_manager.sampler is None:
            self.curriculum_manager.create_curriculum_sampler(
                batch_size=self.config.get('batch_size', 32),
                total_epochs=epochs,
                start_threshold=self.config.get('curriculum_start_threshold', 20),
                end_threshold=self.config.get('curriculum_end_threshold', 128),
                strategy=self.config.get('curriculum_strategy', 'linear')
            )
            
        for epoch in range(1, epochs + 1):
            print(f'\nStarting Epoch {epoch}/{epochs}')
            
            stats = self.curriculum_manager.get_curriculum_stats()
            threshold = stats.get('current_threshold', 'N/A')
            self.curriculum_stats['epoch_thresholds'].append(threshold)
            
            print(f'Curriculum Threshold: {threshold} tokens')
            print(f'Eligible Samples: {stats.get("eligible_samples", "N/A")}')
            
            try:
                self.train_loader = self.curriculum_manager.get_current_dataloader(
                    max_seq_len=self.config.get('max_seq_len', 128),
                    batch_size=self.config.get('batch_size', 32)
                )
            except ValueError as e:
                print(f"Warning: {e}")
                print("Falling back to using all available data...")
                self.train_loader = self.curriculum_manager.create_dataloader(
                    self.curriculum_manager.src_texts,
                    self.curriculum_manager.tgt_texts,
                    batch_size=self.config.get('batch_size', 32),
                    shuffle=True,
                    max_seq_len=self.config.get('max_seq_len', 128)
                )
                
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.curriculum_stats['samples_per_epoch'].append(
                len(self.train_loader.dataset) if hasattr(self.train_loader, 'dataset') else 0
            )
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.training_history['learning_rate'].append(current_lr)
            
            print(f'\nEpoch {epoch} Summary:')
            print(f'Train Loss: {train_loss:.4f}')
            print(f'Validation Loss: {val_loss:.4f}')
            print(f'Learning Rate: {current_lr:.6f}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improvement = 0
                self._save_checkpoint(epoch, best_val_loss, is_best=True)
                print(f'New best model saved! Validation Loss: {best_val_loss:.4f}')
            else:
                no_improvement += 1
                print(f'No improvement for {no_improvement} epochs')
                
            self._save_checkpoint(epoch, val_loss, is_best=False)
            self._save_training_history()
            self._save_curriculum_stats()
            
            self.curriculum_manager.sampler.step()
            
            if no_improvement >= patience:
                print(f'\nEarly stopping triggered after {patience} epochs without improvement')
                break
                
        print('\nTraining completed!')
        print(f'Best Validation Loss: {best_val_loss:.4f}')
        
    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            src = batch['src'].to(self.device)
            tgt = batch['tgt'].to(self.device)
            src_lens = batch['src_lens'].to(self.device)
            tgt_lens = batch['tgt_lens'].to(self.device)
            
            src_mask = (src != self.src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
            tgt_mask = self._generate_tgt_mask(tgt)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            self.optimizer.zero_grad()
            
            syntax_boundaries = None
            if self.use_syntax_bias:
                syntax_boundaries = self._estimate_syntax_boundaries(src, src_lens)
                
            output = self.model(
                src, tgt_input, src_mask, tgt_mask,
                syntax_boundaries=syntax_boundaries,
                src_lengths=src_lens,
                tgt_lengths=tgt_lens
            )
            logits = output['output']
            
            loss = self.criterion(logits, tgt_output)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if (batch_idx + 1) % self.log_interval == 0:
                print(f'Epoch {epoch}, Batch {batch_idx + 1}, Loss: {loss.item():.4f}')
                
        avg_loss = total_loss / num_batches
        self.training_history['train_loss'].append(avg_loss)
        
        return avg_loss
    
    def _estimate_syntax_boundaries(self, src: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = src.shape
        boundaries = torch.zeros(batch_size, seq_len, device=src.device)
        
        punct_tokens = [
            self.src_vocab.get('，', 0),
            self.src_vocab.get('。', 0),
            self.src_vocab.get('、', 0),
            self.src_vocab.get('；', 0),
            self.src_vocab.get('：', 0),
            self.src_vocab.get(',', 0),
            self.src_vocab.get('.', 0),
            self.src_vocab.get(';', 0),
            self.src_vocab.get(':', 0),
        ]
        
        for batch in range(batch_size):
            actual_len = min(int(src_lens[batch]), seq_len)
            for pos in range(actual_len):
                if src[batch, pos].item() in punct_tokens:
                    if pos + 1 < seq_len:
                        boundaries[batch, pos + 1] = 1
                        
        return boundaries
    
    def _save_curriculum_stats(self):
        stats_file = os.path.join(self.log_dir, f'curriculum_stats_{self.model.pos_encoding}.json')
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.curriculum_stats, f, indent=2)


class PositionalEncodingExperiment:
    def __init__(self, config):
        self.config = config
        self.results = {}
        
    def run_experiment(self, pos_encoding_type: str,
                       use_curriculum: bool = True,
                       use_syntax_bias: bool = False) -> Dict:
        print(f"\n{'='*60}")
        print(f"Running Experiment: {pos_encoding_type}")
        print(f"{'='*60}")
        print(f"Curriculum Learning: {use_curriculum}")
        print(f"Syntax Tree Bias: {use_syntax_bias}")
        
        experiment_config = self.config.copy()
        experiment_config['model']['pos_encoding'] = pos_encoding_type
        experiment_config['use_syntax_bias'] = use_syntax_bias
        
        return {
            'pos_encoding': pos_encoding_type,
            'use_curriculum': use_curriculum,
            'use_syntax_bias': use_syntax_bias,
            'config': experiment_config
        }
        
    def compare_encodings(self, encodings: List[str] = None,
                         use_curriculum: bool = True,
                         use_syntax_bias: bool = False) -> Dict:
        if encodings is None:
            encodings = ['rotary', 'flipped', 'rotary_flipped']
            
        print(f"\n{'='*60}")
        print("POSITIONAL ENCODING COMPARISON EXPERIMENT")
        print(f"{'='*60}")
        print(f"Comparing: {encodings}")
        print(f"Curriculum Learning: {use_curriculum}")
        print(f"Syntax Bias: {use_syntax_bias}")
        
        comparison_results = {
            'timestamp': datetime.now().isoformat(),
            'encodings': encodings,
            'use_curriculum': use_curriculum,
            'use_syntax_bias': use_syntax_bias,
            'results': {}
        }
        
        for enc_type in encodings:
            result = self.run_experiment(
                enc_type, 
                use_curriculum=use_curriculum,
                use_syntax_bias=use_syntax_bias
            )
            comparison_results['results'][enc_type] = result
            
        self.results = comparison_results
        return comparison_results
    
    def save_results(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"Experiment results saved to: {filepath}")


class RLTrainer:
    def __init__(self, model: nn.Module, translator,
                 src_vocab, tgt_vocab, config: dict,
                 device: Optional[torch.device] = None,
                 bleu_evaluator=None):
        self.model = model
        self.translator = translator
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model.to(self.device)
        self.model.train()
        
        self.bleu_evaluator = bleu_evaluator
        
        self.optimizer = Adam(
            self.model.parameters(),
            lr=config.get('rl_learning_rate', 1e-5),
            betas=(0.9, 0.98),
            eps=1e-9
        )
        
        self.rl_config = {
            'bleu_weight': config.get('bleu_weight', 0.7),
            'length_weight': config.get('length_weight', 0.3),
            'length_penalty_factor': config.get('length_penalty_factor', 0.1),
            'target_length_ratio': config.get('target_length_ratio', 1.0),
            'max_grad_norm': config.get('max_grad_norm', 1.0),
            'gamma': config.get('gamma', 0.99),
            'baseline_momentum': config.get('baseline_momentum', 0.9)
        }
        
        self.baseline = 0.0
        self.episode_count = 0
        self.reward_history = []
        
    def compute_reward(self, hypothesis: List[str], reference: List[str],
                       src_length: Optional[int] = None,
                       style_config=None) -> Tuple[float, Dict[str, float]]:
        reward_components = {}
        
        if self.bleu_evaluator is not None and len(hypothesis) > 0:
            try:
                bleu_result = self.bleu_evaluator.compute_bleu([reference], [hypothesis])
                bleu_reward = bleu_result['bleu']
            except Exception:
                bleu_reward = 0.0
        else:
            bleu_reward = self._compute_approximate_bleu(hypothesis, reference)
            
        reward_components['bleu_reward'] = bleu_reward
        
        hyp_len = len(hypothesis)
        ref_len = len(reference)
        
        if style_config and hasattr(style_config, 'expected_length_bias'):
            style_bias = style_config.expected_length_bias
        else:
            style_bias = self.rl_config['target_length_ratio']
            
        if src_length is not None and src_length > 0:
            base_length = src_length
            reward_components['src_length_used'] = src_length
        else:
            base_length = ref_len if ref_len > 0 else 10
            reward_components['src_length_used'] = None
            reward_components['used_reference_length'] = True
            
        target_len = base_length * style_bias
        
        min_length = max(3, int(base_length * 0.5))
        max_length = int(base_length * 3.0)
        
        if hyp_len == 0:
            length_penalty = -5.0
        elif hyp_len < min_length:
            under_penalty = (min_length - hyp_len) * self.rl_config['length_penalty_factor'] * 2
            length_penalty = -under_penalty
        elif hyp_len > max_length:
            over_penalty = (hyp_len - max_length) * self.rl_config['length_penalty_factor'] * 2
            length_penalty = -over_penalty
        else:
            length_diff = abs(hyp_len - target_len)
            length_penalty = -self.rl_config['length_penalty_factor'] * length_diff
            
        if target_len > 0:
            length_ratio_score = 1.0 - abs(hyp_len / target_len - 1.0)
            length_ratio_score = max(length_ratio_score, 0.0)
            reward_components['length_ratio_score'] = length_ratio_score
        else:
            length_ratio_score = 0.0
            reward_components['length_ratio_score'] = 0.0
            
        reward_components['target_length'] = target_len
        reward_components['base_length'] = base_length
        reward_components['hypothesis_length'] = hyp_len
        reward_components['reference_length'] = ref_len
        reward_components['length_penalty'] = length_penalty
        reward_components['style_bias'] = style_bias
        
        total_reward = (
            self.rl_config['bleu_weight'] * bleu_reward +
            self.rl_config['length_weight'] * (length_penalty + length_ratio_score)
        )
        
        reward_components['total_reward'] = total_reward
        
        return total_reward, reward_components
    
    def _compute_approximate_bleu(self, hypothesis: List[str], 
                                    reference: List[str], max_n: int = 4) -> float:
        if len(hypothesis) == 0 or len(reference) == 0:
            return 0.0
            
        precisions = []
        
        for n in range(1, max_n + 1):
            hyp_ngrams = self._get_ngrams(hypothesis, n)
            ref_ngrams = self._get_ngrams(reference, n)
            
            if len(hyp_ngrams) == 0:
                precisions.append(0.0)
                continue
                
            hyp_count = Counter(hyp_ngrams)
            ref_count = Counter(ref_ngrams)
            
            matches = 0
            for ngram, count in hyp_count.items():
                matches += min(count, ref_count.get(ngram, 0))
                
            precision = matches / len(hyp_ngrams)
            precisions.append(precision)
            
        if all(p == 0 for p in precisions):
            return 0.0
            
        log_precisions = [math.log(max(p, 1e-8)) for p in precisions]
        geo_mean = math.exp(sum(log_precisions) / len(log_precisions))
        
        hyp_len = len(hypothesis)
        ref_len = len(reference)
        
        if hyp_len > ref_len:
            brevity_penalty = 1.0
        else:
            brevity_penalty = math.exp(1 - ref_len / max(hyp_len, 1))
            
        return brevity_penalty * geo_mean
    
    def _get_ngrams(self, tokens: List[str], n: int) -> List[Tuple]:
        if len(tokens) < n:
            return []
        return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    
    def generate_sequence_with_log_probs(self, enc_output: torch.Tensor, 
                                           src_mask: torch.Tensor,
                                           max_len: int = 128,
                                           style_input=None) -> Tuple[List[int], torch.Tensor, List[torch.Tensor]]:
        batch_size = enc_output.size(0)
        
        sos_token = self.tgt_vocab['<sos>']
        eos_token = self.tgt_vocab['<eos>']
        
        generated_tokens = []
        log_probs = []
        all_probs = []
        
        current_input = torch.full((batch_size, 1), sos_token, 
                                   dtype=torch.long, device=self.device)
        
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        
        for step in range(max_len):
            tgt_mask = self._generate_look_ahead_mask(current_input.size(1))
            tgt_mask = tgt_mask.to(self.device)
            
            with torch.set_grad_enabled(True):
                dec_output, _, _ = self.model.decode(
                    current_input, enc_output, src_mask, tgt_mask
                )
                
                logits = self.model.generator(dec_output[:, -1, :])
                log_probs_step = F.log_softmax(logits, dim=-1)
                
                probs = F.softmax(logits, dim=-1)
                next_tokens = torch.multinomial(probs, 1).squeeze(-1)
                
                selected_log_probs = log_probs_step.gather(1, next_tokens.unsqueeze(-1)).squeeze(-1)
                
                generated_tokens.append(next_tokens.cpu().tolist())
                log_probs.append(selected_log_probs)
                all_probs.append(probs)
                
                next_tokens[finished] = eos_token
                finished = finished | (next_tokens == eos_token)
                
                current_input = torch.cat([current_input, next_tokens.unsqueeze(-1)], dim=-1)
                
                if finished.all():
                    break
                    
        return generated_tokens, torch.stack(log_probs, dim=1), all_probs
    
    def _generate_look_ahead_mask(self, seq_len: int) -> torch.Tensor:
        mask = (torch.triu(torch.ones(seq_len, seq_len), diagonal=1) == 0)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask.unsqueeze(0).unsqueeze(0)
    
    def train_episode(self, src: torch.Tensor, tgt: torch.Tensor,
                      src_lens: torch.Tensor, tgt_lens: torch.Tensor,
                      references: List[List[str]],
                      style_name: str = None,
                      style_config=None) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad()
        
        batch_size = src.size(0)
        
        src_mask = (src != self.src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
        
        enc_output, _ = self.model.encode(
            src, src_mask, style_name=style_name
        )
        
        generated_tokens, log_probs, _ = self.generate_sequence_with_log_probs(
            enc_output, src_mask, 
            max_len=self.config.get('max_seq_len', 128),
            style_name=style_name
        )
        
        rewards = []
        all_reward_components = []
        
        for i in range(batch_size):
            hyp_tokens = [generated_tokens[t][i] for t in range(len(generated_tokens))]
            
            eos_idx = -1
            for t, tok in enumerate(hyp_tokens):
                if tok == self.tgt_vocab['<eos>']:
                    eos_idx = t
                    break
                    
            if eos_idx > 0:
                hyp_tokens = hyp_tokens[:eos_idx]
                
            hypothesis = self.tgt_vocab.indices_to_words(hyp_tokens)
            reference = references[i]
            
            reward, reward_components = self.compute_reward(
                hypothesis, reference, src_lens[i].item(), style_config
            )
            
            rewards.append(reward)
            all_reward_components.append(reward_components)
            
        rewards_tensor = torch.tensor(rewards, dtype=torch.float, device=self.device)
        
        self.baseline = (
            self.rl_config['baseline_momentum'] * self.baseline +
            (1 - self.rl_config['baseline_momentum']) * rewards_tensor.mean().item()
        )
        
        advantages = rewards_tensor - self.baseline
        
        seq_len = log_probs.size(1)
        advantages_expanded = advantages.unsqueeze(1).expand(-1, seq_len)
        
        loss = -(log_probs * advantages_expanded).mean()
        
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 
            self.rl_config['max_grad_norm']
        )
        
        self.optimizer.step()
        
        self.episode_count += 1
        
        avg_reward = sum(rewards) / len(rewards)
        self.reward_history.append(avg_reward)
        
        metrics = {
            'loss': loss.item(),
            'avg_reward': avg_reward,
            'baseline': self.baseline,
            'avg_bleu': sum(rc['bleu_reward'] for rc in all_reward_components) / len(all_reward_components)
        }
        
        return metrics
    
    def evaluate_with_style(self, test_data, style_names: List[str],
                            max_samples: int = 100) -> Dict:
        from models.style_adapter import get_style_config
        import time
        
        results = {}
        
        for style_name in style_names:
            print(f"\nEvaluating with style: {style_name}")
            style_config = get_style_config(style_name)
            
            total_bleu = 0.0
            total_inference_time = 0.0
            count = 0
            
            hypotheses_all = []
            references_all = []
            
            for i, batch in enumerate(test_data):
                if count >= max_samples:
                    break
                    
                src = batch['src'].to(self.device)
                src_lens = batch['src_lens']
                
                for j in range(src.size(0)):
                    if count >= max_samples:
                        break
                        
                    start_time = time.time()
                    
                    src_single = src[j:j+1]
                    src_mask = (src_single != self.src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
                    
                    with torch.no_grad():
                        enc_output, _ = self.model.encode(
                            src_single, src_mask, style_name=style_name
                        )
                        
                        hyp_tokens = self._greedy_decode(enc_output, src_mask)
                        
                    inference_time = time.time() - start_time
                    
                    hypothesis = self.tgt_vocab.indices_to_words(hyp_tokens)
                    
                    if '<eos>' in hypothesis:
                        hypothesis = hypothesis[:hypothesis.index('<eos>')]
                    if '<sos>' in hypothesis:
                        hypothesis = hypothesis[hypothesis.index('<sos>') + 1:]
                        
                    hypotheses_all.append(hypothesis)
                    total_inference_time += inference_time
                    count += 1
                    
            avg_inference_time = total_inference_time / count if count > 0 else 0
            
            results[style_name] = {
                'avg_inference_time': avg_inference_time,
                'num_samples': count,
                'style_config': {
                    'name': style_config.style_name,
                    'description': style_config.description,
                    'expected_length_bias': style_config.expected_length_bias
                }
            }
            
        return results
    
    def _greedy_decode(self, enc_output: torch.Tensor, src_mask: torch.Tensor,
                        max_len: int = 128) -> List[int]:
        batch_size = enc_output.size(0)
        
        sos_token = self.tgt_vocab['<sos>']
        eos_token = self.tgt_vocab['<eos>']
        
        current_input = torch.full((batch_size, 1), sos_token,
                                   dtype=torch.long, device=self.device)
        
        for _ in range(max_len):
            tgt_mask = self._generate_look_ahead_mask(current_input.size(1))
            tgt_mask = tgt_mask.to(self.device)
            
            dec_output, _, _ = self.model.decode(
                current_input, enc_output, src_mask, tgt_mask
            )
            
            logits = self.model.generator(dec_output[:, -1, :])
            next_tokens = logits.argmax(dim=-1)
            
            current_input = torch.cat([current_input, next_tokens.unsqueeze(-1)], dim=-1)
            
            if next_tokens[0].item() == eos_token:
                break
                
        return current_input[0].cpu().tolist()


class StyleComparisonExperiment:
    def __init__(self, config):
        self.config = config
        self.results = {}
        
    def run_comparison(self, trainer, test_data, style_names: List[str],
                       max_samples: int = 100) -> Dict:
        print("\n" + "=" * 60)
        print("STYLE COMPARISON EXPERIMENT")
        print("=" * 60)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'styles': style_names,
            'max_samples': max_samples,
            'results': {}
        }
        
        for style_name in style_names:
            print(f"\nTesting style: {style_name}")
            
            style_results = trainer.evaluate_with_style(
                test_data, [style_name], max_samples
            )
            
            results['results'][style_name] = style_results.get(style_name, {})
            
            if style_name in style_results:
                print(f"  Average inference time: {style_results[style_name]['avg_inference_time']:.4f}s")
                
        self.results = results
        return results
    
    def save_results(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"Style comparison results saved to: {filepath}")
