import os
import re
import pickle
from collections import Counter
from typing import List, Tuple, Dict
import torch
from torch.utils.data import Dataset, DataLoader
import jieba


class Vocabulary:
    def __init__(self, specials: List[str] = None):
        self.specials = specials or ['<pad>', '<unk>', '<sos>', '<eos>']
        self.word2idx = {}
        self.idx2word = {}
        self.counter = Counter()
        
        for token in self.specials:
            self.add_word(token)
            
    def add_word(self, word: str):
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
            
    def build_vocab(self, texts: List[str], min_freq: int = 5):
        for text in texts:
            self.counter.update(text.split())
            
        for word, freq in self.counter.items():
            if freq >= min_freq:
                self.add_word(word)
                
    def __len__(self) -> int:
        return len(self.word2idx)
    
    def __getitem__(self, word: str) -> int:
        return self.word2idx.get(word, self.word2idx['<unk>'])
    
    def indices_to_words(self, indices: List[int]) -> List[str]:
        return [self.idx2word.get(idx, '<unk>') for idx in indices]
    
    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'counter': self.counter,
                'specials': self.specials
            }, f)
            
    @classmethod
    def load(cls, filepath: str) -> 'Vocabulary':
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            
        vocab = cls(data['specials'])
        vocab.word2idx = data['word2idx']
        vocab.idx2word = data['idx2word']
        vocab.counter = data['counter']
        
        return vocab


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


class ParallelDataset(Dataset):
    def __init__(self, src_texts: List[str], tgt_texts: List[str],
                 src_vocab: Vocabulary, tgt_vocab: Vocabulary,
                 max_seq_len: int = 128):
        assert len(src_texts) == len(tgt_texts), "Source and target texts must have the same length"
        
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_seq_len = max_seq_len
        
    def __len__(self) -> int:
        return len(self.src_texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        src_tokens = self.src_texts[idx].split()
        tgt_tokens = self.tgt_texts[idx].split()
        
        src_indices = [self.src_vocab[token] for token in src_tokens]
        tgt_indices = [self.tgt_vocab[token] for token in tgt_tokens]
        
        src_indices = src_indices[:self.max_seq_len]
        tgt_indices = tgt_indices[:self.max_seq_len]
        
        src_pad_len = self.max_seq_len - len(src_indices)
        tgt_pad_len = self.max_seq_len - len(tgt_indices)
        
        src_indices = src_indices + [self.src_vocab['<pad>']] * src_pad_len
        tgt_indices = tgt_indices + [self.tgt_vocab['<pad>']] * tgt_pad_len
        
        return {
            'src': torch.tensor(src_indices, dtype=torch.long),
            'tgt': torch.tensor(tgt_indices, dtype=torch.long),
            'src_len': torch.tensor(min(len(src_tokens), self.max_seq_len), dtype=torch.long),
            'tgt_len': torch.tensor(min(len(tgt_tokens), self.max_seq_len), dtype=torch.long)
        }


class DataManager:
    def __init__(self, config: Dict):
        self.config = config
        self.src_vocab = Vocabulary()
        self.tgt_vocab = Vocabulary()
        
    def load_parallel_data(self, filepath: str) -> Tuple[List[str], List[str]]:
        src_texts = []
        tgt_texts = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and '\t' in line:
                    src, tgt = line.split('\t', 1)
                    src_texts.append(TextProcessor.clean_text(src))
                    tgt_texts.append(TextProcessor.clean_text(tgt))
                    
        return src_texts, tgt_texts
    
    def preprocess_data(self, src_texts: List[str], tgt_texts: List[str],
                        build_vocab: bool = False, min_freq: int = 5) -> Tuple[List[str], List[str]]:
        processed_src = []
        processed_tgt = []
        
        for src, tgt in zip(src_texts, tgt_texts):
            src_tokenized = TextProcessor.tokenize_chinese(src)
            tgt_tokenized = TextProcessor.tokenize_english(tgt)
            
            src_with_special = TextProcessor.add_special_tokens(src_tokenized, add_sos=False)
            tgt_with_special = TextProcessor.add_special_tokens(tgt_tokenized)
            
            processed_src.append(src_with_special)
            processed_tgt.append(tgt_with_special)
            
        if build_vocab:
            self.src_vocab.build_vocab(processed_src, min_freq)
            self.tgt_vocab.build_vocab(processed_tgt, min_freq)
            
        return processed_src, processed_tgt
    
    def create_dataloader(self, src_texts: List[str], tgt_texts: List[str],
                          batch_size: int = 32, shuffle: bool = True,
                          max_seq_len: int = 128) -> DataLoader:
        dataset = ParallelDataset(
            src_texts, tgt_texts,
            self.src_vocab, self.tgt_vocab,
            max_seq_len
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._collate_fn
        )
    
    @staticmethod
    def _collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        src = torch.stack([item['src'] for item in batch])
        tgt = torch.stack([item['tgt'] for item in batch])
        src_lens = torch.stack([item['src_len'] for item in batch])
        tgt_lens = torch.stack([item['tgt_len'] for item in batch])
        
        return {
            'src': src,
            'tgt': tgt,
            'src_lens': src_lens,
            'tgt_lens': tgt_lens
        }
    
    def save_vocabs(self, filepath: str):
        vocab_data = {
            'src_vocab': {
                'word2idx': self.src_vocab.word2idx,
                'idx2word': self.src_vocab.idx2word,
                'counter': self.src_vocab.counter,
                'specials': self.src_vocab.specials
            },
            'tgt_vocab': {
                'word2idx': self.tgt_vocab.word2idx,
                'idx2word': self.tgt_vocab.idx2word,
                'counter': self.tgt_vocab.counter,
                'specials': self.tgt_vocab.specials
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(vocab_data, f)
            
    def load_vocabs(self, filepath: str):
        with open(filepath, 'rb') as f:
            vocab_data = pickle.load(f)
            
        self.src_vocab = Vocabulary(vocab_data['src_vocab']['specials'])
        self.src_vocab.word2idx = vocab_data['src_vocab']['word2idx']
        self.src_vocab.idx2word = vocab_data['src_vocab']['idx2word']
        self.src_vocab.counter = vocab_data['src_vocab']['counter']
        
        self.tgt_vocab = Vocabulary(vocab_data['tgt_vocab']['specials'])
        self.tgt_vocab.word2idx = vocab_data['tgt_vocab']['word2idx']
        self.tgt_vocab.idx2word = vocab_data['tgt_vocab']['idx2word']
        self.tgt_vocab.counter = vocab_data['tgt_vocab']['counter']


class CurriculumLearningSampler:
    def __init__(self, src_lengths: List[int], tgt_lengths: List[int],
                 batch_size: int, total_epochs: int,
                 start_threshold: int = 20, end_threshold: int = 128,
                 strategy: str = 'linear'):
        self.src_lengths = src_lengths
        self.tgt_lengths = tgt_lengths
        self.batch_size = batch_size
        self.total_epochs = total_epochs
        self.start_threshold = start_threshold
        self.end_threshold = end_threshold
        self.strategy = strategy
        
        self.current_epoch = 0
        self.indices = list(range(len(src_lengths)))
        
        self._sort_by_length()
        
    def _sort_by_length(self):
        combined = list(zip(self.indices, self.src_lengths, self.tgt_lengths))
        combined.sort(key=lambda x: max(x[1], x[2]))
        self.sorted_indices = [x[0] for x in combined]
        self.sorted_lengths = [max(x[1], x[2]) for x in combined]
        
    def get_current_threshold(self) -> int:
        if self.strategy == 'linear':
            progress = self.current_epoch / max(self.total_epochs - 1, 1)
            threshold = int(self.start_threshold + progress * (self.end_threshold - self.start_threshold))
        elif self.strategy == 'exponential':
            progress = self.current_epoch / max(self.total_epochs - 1, 1)
            ratio = (self.end_threshold / self.start_threshold) ** progress
            threshold = int(self.start_threshold * ratio)
        elif self.strategy == 'step':
            step_size = self.total_epochs // 5
            step = min(self.current_epoch // step_size, 4)
            threshold = self.start_threshold + step * (self.end_threshold - self.start_threshold) // 4
        else:
            threshold = self.end_threshold
            
        return min(threshold, self.end_threshold)
    
    def get_epoch_indices(self) -> List[int]:
        threshold = self.get_current_threshold()
        
        eligible_indices = []
        for idx, length in zip(self.sorted_indices, self.sorted_lengths):
            if length <= threshold:
                eligible_indices.append(idx)
                
        import random
        random.shuffle(eligible_indices)
        
        num_batches = len(eligible_indices) // self.batch_size
        selected_indices = eligible_indices[:num_batches * self.batch_size]
        
        return selected_indices
    
    def step(self):
        self.current_epoch += 1
        
    def reset(self):
        self.current_epoch = 0


class CurriculumDataManager(DataManager):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.src_texts = []
        self.tgt_texts = []
        self.src_lengths = []
        self.tgt_lengths = []
        self.sampler = None
        
    def load_and_prepare_curriculum(self, filepath: str, build_vocab: bool = False,
                                     min_freq: int = 5) -> Tuple[List[str], List[str]]:
        src_texts, tgt_texts = self.load_parallel_data(filepath)
        
        processed_src, processed_tgt = self.preprocess_data(
            src_texts, tgt_texts, build_vocab, min_freq
        )
        
        self.src_texts = processed_src
        self.tgt_texts = processed_tgt
        
        self.src_lengths = [len(text.split()) for text in processed_src]
        self.tgt_lengths = [len(text.split()) for text in processed_tgt]
        
        return processed_src, processed_tgt
    
    def create_curriculum_sampler(self, batch_size: int, total_epochs: int,
                                    start_threshold: int = 20, end_threshold: int = 128,
                                    strategy: str = 'linear') -> CurriculumLearningSampler:
        self.sampler = CurriculumLearningSampler(
            src_lengths=self.src_lengths,
            tgt_lengths=self.tgt_lengths,
            batch_size=batch_size,
            total_epochs=total_epochs,
            start_threshold=start_threshold,
            end_threshold=end_threshold,
            strategy=strategy
        )
        return self.sampler
    
    def get_current_dataloader(self, max_seq_len: int = 128,
                                batch_size: int = 32) -> DataLoader:
        if self.sampler is None:
            raise ValueError("Curriculum sampler not initialized. Call create_curriculum_sampler first.")
            
        current_indices = self.sampler.get_epoch_indices()
        
        if not current_indices:
            threshold = self.sampler.get_current_threshold()
            raise ValueError(f"No eligible data for current threshold {threshold}. "
                           f"Consider lowering start_threshold or increasing epochs.")
            
        current_src = [self.src_texts[i] for i in current_indices]
        current_tgt = [self.tgt_texts[i] for i in current_indices]
        
        return self.create_dataloader(
            current_src, current_tgt,
            batch_size=batch_size,
            shuffle=True,
            max_seq_len=max_seq_len
        )
    
    def get_curriculum_stats(self) -> Dict:
        if self.sampler is None:
            return {'error': 'Curriculum sampler not initialized'}
            
        threshold = self.sampler.get_current_threshold()
        current_indices = self.sampler.get_epoch_indices()
        
        eligible_count = sum(1 for l in self.sampler.sorted_lengths if l <= threshold)
        
        return {
            'current_epoch': self.sampler.current_epoch,
            'current_threshold': threshold,
            'total_samples': len(self.src_lengths),
            'eligible_samples': eligible_count,
            'selected_samples': len(current_indices),
            'min_length': min(self.src_lengths + self.tgt_lengths),
            'max_length': max(self.src_lengths + self.tgt_lengths),
            'avg_length': sum(self.src_lengths + self.tgt_lengths) / (2 * len(self.src_lengths))
        }
