import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class AttentionConfig:
    use_rotary: bool = False
    rotary_emb: Optional[nn.Module] = None
    use_syntax_bias: bool = False
    syntax_boundaries: Optional[torch.Tensor] = None
    padding_mask: Optional[torch.Tensor] = None
    seq_lengths: Optional[torch.Tensor] = None
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(cls, 
               use_rotary: bool = False,
               rotary_emb: Optional[nn.Module] = None,
               use_syntax_bias: bool = False,
               syntax_boundaries: Optional[torch.Tensor] = None,
               padding_mask: Optional[torch.Tensor] = None,
               seq_lengths: Optional[torch.Tensor] = None,
               **kwargs) -> 'AttentionConfig':
        return cls(
            use_rotary=use_rotary,
            rotary_emb=rotary_emb,
            use_syntax_bias=use_syntax_bias,
            syntax_boundaries=syntax_boundaries,
            padding_mask=padding_mask,
            seq_lengths=seq_lengths,
            extra_kwargs=kwargs
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'use_rotary': self.use_rotary,
            'rotary_emb': self.rotary_emb,
            'use_syntax_bias': self.use_syntax_bias,
            'syntax_boundaries': self.syntax_boundaries,
            'padding_mask': self.padding_mask,
            'seq_lengths': self.seq_lengths,
            **self.extra_kwargs
        }
    
    def clone(self) -> 'AttentionConfig':
        return AttentionConfig(
            use_rotary=self.use_rotary,
            rotary_emb=self.rotary_emb,
            use_syntax_bias=self.use_syntax_bias,
            syntax_boundaries=self.syntax_boundaries,
            padding_mask=self.padding_mask,
            seq_lengths=self.seq_lengths,
            extra_kwargs=self.extra_kwargs.copy()
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1,
                 use_syntax_bias: bool = False, max_len: int = 5000):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_syntax_bias = use_syntax_bias
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        if use_syntax_bias:
            self.syntax_bias = SyntaxTreeBias(n_heads, max_len)
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                mask: torch.Tensor = None, use_rotary: bool = False,
                rotary_emb: nn.Module = None, syntax_boundaries: Optional[torch.Tensor] = None,
                attn_config: Optional[AttentionConfig] = None) -> tuple:
        if attn_config is not None:
            use_rotary = attn_config.use_rotary
            rotary_emb = attn_config.rotary_emb
            if syntax_boundaries is None:
                syntax_boundaries = attn_config.syntax_boundaries
            if not self.use_syntax_bias:
                self.use_syntax_bias = attn_config.use_syntax_bias
        
        batch_size = q.size(0)
        seq_len_q = q.size(1)
        seq_len_k = k.size(1)
        
        q = self.W_q(q)
        k = self.W_k(k)
        v = self.W_v(v)
        
        q = q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        if use_rotary and rotary_emb is not None:
            q, k = rotary_emb(q, k)
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if self.use_syntax_bias:
            syntax_bias_scores = self.syntax_bias(
                batch_size, seq_len_q, seq_len_k, 
                q.device, syntax_boundaries
            )
            attn_weights = attn_weights + syntax_bias_scores
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        output = torch.matmul(attn_weights, v)
        
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(output)
        
        return output, attn_weights


class SyntaxTreeBias(nn.Module):
    def __init__(self, n_heads: int, max_len: int = 5000, 
                 num_phrase_types: int = 5):
        super().__init__()
        self.n_heads = n_heads
        self.max_len = max_len
        self.num_phrase_types = num_phrase_types
        
        self.global_bias = nn.Parameter(torch.zeros(n_heads, max_len, max_len))
        
        self.distance_embedding = nn.Embedding(2 * max_len, n_heads)
        
        self.phrase_type_embedding = nn.Embedding(num_phrase_types, n_heads)
        
        self.phrase_gate = nn.Sequential(
            nn.Linear(2, n_heads // 2),
            nn.Tanh(),
            nn.Linear(n_heads // 2, 1),
            nn.Sigmoid()
        )
        
        self._init_bias()
        
    def _init_bias(self):
        nn.init.normal_(self.global_bias, mean=0.0, std=0.02)
        nn.init.normal_(self.distance_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.phrase_type_embedding.weight, mean=0.0, std=0.02)
        
    def forward(self, batch_size: int, q_len: int, k_len: int,
                device: torch.device, 
                syntax_boundaries: Optional[torch.Tensor] = None) -> torch.Tensor:
        q_indices = torch.arange(q_len, device=device).unsqueeze(1)
        k_indices = torch.arange(k_len, device=device).unsqueeze(0)
        
        distance = q_indices - k_indices
        distance_clamped = torch.clamp(distance + self.max_len, 0, 2 * self.max_len - 1)
        
        distance_bias = self.distance_embedding(distance_clamped)
        distance_bias = distance_bias.permute(2, 0, 1)
        
        global_bias = self.global_bias[:, :q_len, :k_len]
        
        combined_bias = global_bias + distance_bias
        
        if syntax_boundaries is not None:
            phrase_bias = self._compute_phrase_bias(syntax_boundaries, q_len, k_len, device)
            gate_input = torch.tensor([[q_len, k_len]], device=device, dtype=torch.float)
            gate = self.phrase_gate(gate_input).squeeze()
            combined_bias = gate * phrase_bias + (1 - gate) * combined_bias
        
        combined_bias = combined_bias.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        return combined_bias
    
    def _compute_phrase_bias(self, syntax_boundaries: torch.Tensor, 
                              q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
        batch_size = syntax_boundaries.size(0) if syntax_boundaries.dim() > 1 else 1
        
        phrase_bias = torch.zeros(self.n_heads, q_len, k_len, device=device)
        
        is_same_phrase = torch.zeros(q_len, k_len, device=device, dtype=torch.bool)
        
        if syntax_boundaries.dim() == 1:
            boundaries = syntax_boundaries
            current_phrase_start = 0
            for i in range(q_len):
                if i < len(boundaries) and boundaries[i] == 1:
                    current_phrase_start = i
                for j in range(k_len):
                    if current_phrase_start <= j <= i:
                        is_same_phrase[i, j] = True
                        is_same_phrase[j, i] = True
        
        for head in range(self.n_heads):
            same_phrase_bonus = 2.0
            cross_phrase_penalty = -0.5
            
            phrase_bias[head] = torch.where(
                is_same_phrase,
                torch.full_like(is_same_phrase, same_phrase_bonus, dtype=torch.float),
                torch.full_like(is_same_phrase, cross_phrase_penalty, dtype=torch.float)
            )
        
        return phrase_bias


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.W_1 = nn.Linear(d_model, d_ff)
        self.W_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_2(self.dropout(F.relu(self.W_1(x))))


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class SublayerConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, sublayer: nn.Module) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))
