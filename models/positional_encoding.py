import torch
import torch.nn as nn
import math
from typing import Optional, Tuple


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


class FlippedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, base: float = 10000.0, 
                 dropout: float = 0.1, use_bidirectional: bool = True):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.base = base
        self.use_bidirectional = use_bidirectional
        self.dropout = nn.Dropout(p=dropout)
        
        self.gate_input_dim = d_model * 3 + d_model + 4
        self.gate_hidden_dim = d_model
        
        self.gate = nn.Sequential(
            nn.Linear(self.gate_input_dim, self.gate_hidden_dim),
            nn.LayerNorm(self.gate_hidden_dim),
            nn.Tanh(),
            nn.Linear(self.gate_hidden_dim, self.gate_hidden_dim // 2),
            nn.LayerNorm(self.gate_hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(self.gate_hidden_dim // 2, 2),
            nn.Softmax(dim=-1)
        )
        
        self.len_embedding = nn.Embedding(max_len + 1, d_model)
        
        self._build_positional_encodings(max_len, d_model, base)
        
    def _build_positional_encodings(self, max_len: int, d_model: int, base: float):
        pe_forward = torch.zeros(max_len, d_model)
        pe_backward = torch.zeros(max_len, d_model)
        
        position_forward = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        position_backward = torch.arange(max_len - 1, -1, -1, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(base) / d_model))
        
        pe_forward[:, 0::2] = torch.sin(position_forward * div_term)
        pe_forward[:, 1::2] = torch.cos(position_forward * div_term)
        
        pe_backward[:, 0::2] = torch.sin(position_backward * div_term)
        pe_backward[:, 1::2] = torch.cos(position_backward * div_term)
        
        pe_forward = pe_forward.unsqueeze(0)
        pe_backward = pe_backward.unsqueeze(0)
        
        self.register_buffer('pe_forward', pe_forward)
        self.register_buffer('pe_backward', pe_backward)
        
    def _build_gate_input(self, x: torch.Tensor, 
                          seq_lengths: Optional[torch.Tensor] = None,
                          padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        gate_components = []
        
        gate_components.append(x)
        
        if padding_mask is not None:
            if padding_mask.dim() == 4:
                padding_mask = padding_mask[:, 0, 0, :]
            elif padding_mask.dim() == 3:
                padding_mask = padding_mask[:, 0, :]
            elif padding_mask.dim() != 2:
                padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=x.device)
        else:
            padding_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=x.device)
            
        padding_mask_float = padding_mask.unsqueeze(-1).float()
        
        x_masked = x * padding_mask_float
        
        valid_count = padding_mask.sum(dim=1, keepdim=True).float() + 1e-8
        mean_pooled = x_masked.sum(dim=1, keepdim=True) / valid_count.unsqueeze(-1)
        mean_pooled = mean_pooled.expand(-1, seq_len, -1)
        gate_components.append(mean_pooled)
        
        x_for_max = x_masked.masked_fill(~padding_mask.unsqueeze(-1), float('-inf'))
        max_pooled, _ = x_for_max.max(dim=1, keepdim=True)
        max_pooled = max_pooled.masked_fill(max_pooled == float('-inf'), 0.0)
        max_pooled = max_pooled.expand(-1, seq_len, -1)
        gate_components.append(max_pooled)
        
        if seq_lengths is not None:
            if seq_lengths.dim() == 0:
                seq_lengths = seq_lengths.unsqueeze(0)
            
            if seq_lengths.dim() == 1:
                seq_lengths_batch = seq_lengths.unsqueeze(1).expand(-1, seq_len)
            else:
                seq_lengths_batch = seq_lengths[:, :seq_len]
                
            len_norm = seq_lengths_batch.float() / self.max_len
            len_norm = len_norm.unsqueeze(-1)
            gate_components.append(len_norm)
            
            len_embed_indices = torch.clamp(seq_lengths_batch.long(), 0, self.max_len)
            len_embed = self.len_embedding(len_embed_indices)
            gate_components.append(len_embed)
        else:
            default_len = torch.full((batch_size, seq_len, 1), 
                                      seq_len / self.max_len, 
                                      dtype=torch.float, device=x.device)
            gate_components.append(default_len)
            
            default_embed = torch.zeros(batch_size, seq_len, d_model, 
                                         dtype=torch.float, device=x.device)
            gate_components.append(default_embed)
            
        position_ratios = torch.arange(seq_len, device=x.device).float() / max(seq_len, 1)
        position_ratios = position_ratios.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, -1)
        gate_components.append(position_ratios)
        
        rev_position_ratios = torch.flip(position_ratios, dims=[1])
        gate_components.append(rev_position_ratios)
        
        gate_input = torch.cat(gate_components, dim=-1)
        
        actual_dim = gate_input.size(-1)
        expected_dim = self.gate_input_dim
        
        if actual_dim != expected_dim:
            if not hasattr(self, '_gate_adapter'):
                self._gate_adapter = nn.Linear(actual_dim, expected_dim).to(x.device)
                nn.init.xavier_uniform_(self._gate_adapter.weight)
            gate_input = self._gate_adapter(gate_input)
        
        return gate_input
        
    def forward(self, x: torch.Tensor, seq_lengths: Optional[torch.Tensor] = None,
                padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        pe_fwd = self.pe_forward[:, :seq_len, :]
        pe_bwd = self.pe_backward[:, :seq_len, :]
        
        if self.use_bidirectional:
            try:
                gate_input = self._build_gate_input(x, seq_lengths, padding_mask)
                gates = self.gate(gate_input)
                gate_fwd = gates[..., 0:1]
                gate_bwd = gates[..., 1:2]
                
                pe_combined = gate_fwd * pe_fwd + gate_bwd * pe_bwd
            except Exception as e:
                print(f"Warning: Gate computation failed, using equal weights. Error: {e}")
                pe_combined = 0.5 * pe_fwd + 0.5 * pe_bwd
        else:
            pe_combined = pe_fwd + pe_bwd
            
        x = x + pe_combined
        return self.dropout(x)


class RotaryFlippedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.base = base
        
        self.rotary_forward = RotaryPositionalEncoding(d_model // 2, max_len, base)
        self.rotary_backward = RotaryPositionalEncoding(d_model // 2, max_len, base)
        
        self.mix_weights = nn.Parameter(torch.ones(2) / 2.0)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_fwd, q_bwd = q.chunk(2, dim=-1)
        k_fwd, k_bwd = k.chunk(2, dim=-1)
        
        q_fwd_rot, k_fwd_rot = self.rotary_forward(q_fwd, k_fwd)
        
        seq_len = q.size(2)
        q_bwd_flipped = torch.flip(q_bwd, dims=[2])
        k_bwd_flipped = torch.flip(k_bwd, dims=[2])
        q_bwd_rot, k_bwd_rot = self.rotary_backward(q_bwd_flipped, k_bwd_flipped)
        q_bwd_rot = torch.flip(q_bwd_rot, dims=[2])
        k_bwd_rot = torch.flip(k_bwd_rot, dims=[2])
        
        mix_weights = torch.softmax(self.mix_weights, dim=0)
        q_out = mix_weights[0] * q_fwd_rot + mix_weights[1] * q_bwd_rot
        k_out = mix_weights[0] * k_fwd_rot + mix_weights[1] * k_bwd_rot
        
        q_out = torch.cat([q_fwd_rot, q_bwd_rot], dim=-1)
        k_out = torch.cat([k_fwd_rot, k_bwd_rot], dim=-1)
        
        return q_out, k_out
