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
