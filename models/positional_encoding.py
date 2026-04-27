import torch
import torch.nn as nn
import math


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Embedding(max_len, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        position = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = x + self.pe(position)
        return self.dropout(x)


class RotaryPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.base = base
        
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)
        
        self._set_cos_sin_cache(max_len, d_model, inv_freq.device)
        
    def _set_cos_sin_cache(self, seq_len: int, d_model: int, device: torch.device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        seq_len_q = q.size(2)
        seq_len_k = k.size(2)
        max_seq_len = max(seq_len_q, seq_len_k)
        
        if max_seq_len > self.cos_cached.size(2):
            self._set_cos_sin_cache(max_seq_len, self.d_model, q.device)
            
        cos = self.cos_cached[:, :, :seq_len_q, :]
        sin = self.sin_cached[:, :, :seq_len_q, :]
        
        q_rot = self._rotate_half(q)
        q_out = (q * cos) + (q_rot * sin)
        
        cos_k = self.cos_cached[:, :, :seq_len_k, :]
        sin_k = self.sin_cached[:, :, :seq_len_k, :]
        
        k_rot = self._rotate_half(k)
        k_out = (k * cos_k) + (k_rot * sin_k)
        
        return q_out, k_out
    
    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
