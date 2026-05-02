import torch
import torch.nn as nn
from typing import Optional
from .layers import (
    MultiHeadAttention, PositionWiseFeedForward, LayerNorm, SublayerConnection,
    AttentionConfig
)
from .positional_encoding import (
    SinusoidalPositionalEncoding, LearnablePositionalEncoding, 
    RotaryPositionalEncoding, FlippedPositionalEncoding, RotaryFlippedPositionalEncoding
)


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 use_syntax_bias: bool = False, max_len: int = 5000):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, use_syntax_bias, max_len)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout, use_syntax_bias, max_len)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        self.sublayer3 = SublayerConnection(d_model, dropout)
        
    def forward(self, x: torch.Tensor, enc_output: torch.Tensor,
                src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None,
                use_rotary: bool = False, rotary_emb: nn.Module = None,
                syntax_boundaries: Optional[torch.Tensor] = None,
                self_attn_config: Optional[AttentionConfig] = None,
                cross_attn_config: Optional[AttentionConfig] = None) -> tuple:
        if self_attn_config is not None:
            x, self_attn_weights = self.sublayer1(
                x, 
                lambda x: self.self_attn(x, x, x, tgt_mask, attn_config=self_attn_config)
            )
        else:
            x, self_attn_weights = self.sublayer1(
                x, 
                lambda x: self.self_attn(x, x, x, tgt_mask, use_rotary, rotary_emb, syntax_boundaries)
            )
        
        if cross_attn_config is not None:
            x, cross_attn_weights = self.sublayer2(
                x, 
                lambda x: self.cross_attn(x, enc_output, enc_output, src_mask, attn_config=cross_attn_config)
            )
        else:
            x, cross_attn_weights = self.sublayer2(
                x, 
                lambda x: self.cross_attn(x, enc_output, enc_output, src_mask, use_rotary, rotary_emb, syntax_boundaries)
            )
        
        x = self.sublayer3(x, self.feed_forward)
        
        return x, self_attn_weights, cross_attn_weights


class Decoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int, n_heads: int, d_ff: int,
                 vocab_size: int, max_len: int, pos_encoding: str = 'sinusoidal',
                 dropout: float = 0.1, use_syntax_bias: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.pos_encoding_type = pos_encoding
        self.use_syntax_bias = use_syntax_bias
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        if pos_encoding == 'sinusoidal':
            self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)
            self.rotary_emb = None
            self.use_rotary = False
        elif pos_encoding == 'learnable':
            self.pos_encoding = LearnablePositionalEncoding(d_model, max_len, dropout)
            self.rotary_emb = None
            self.use_rotary = False
        elif pos_encoding == 'rotary':
            self.pos_encoding = None
            self.rotary_emb = RotaryPositionalEncoding(d_model, max_len)
            self.use_rotary = True
        elif pos_encoding == 'flipped':
            self.pos_encoding = FlippedPositionalEncoding(d_model, max_len, dropout=dropout)
            self.rotary_emb = None
            self.use_rotary = False
        elif pos_encoding == 'rotary_flipped':
            self.pos_encoding = None
            self.rotary_emb = RotaryFlippedPositionalEncoding(d_model, max_len)
            self.use_rotary = True
        else:
            raise ValueError(f"Unknown positional encoding type: {pos_encoding}")
        
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout, use_syntax_bias, max_len) 
            for _ in range(n_layers)
        ])
        
        self.norm = LayerNorm(d_model)
        
    def forward(self, tgt: torch.Tensor, enc_output: torch.Tensor,
                src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None,
                syntax_boundaries: Optional[torch.Tensor] = None,
                seq_lengths: Optional[torch.Tensor] = None) -> tuple:
        x = self.embedding(tgt)
        
        if self.pos_encoding is not None:
            if hasattr(self.pos_encoding, 'use_bidirectional') and seq_lengths is not None:
                x = self.pos_encoding(x, seq_lengths)
            else:
                x = self.pos_encoding(x)
        
        self_attn_weights_list = []
        cross_attn_weights_list = []
        
        for layer in self.layers:
            x, self_attn_weights, cross_attn_weights = layer(
                x, enc_output, src_mask, tgt_mask,
                use_rotary=self.use_rotary,
                rotary_emb=self.rotary_emb,
                syntax_boundaries=syntax_boundaries
            )
            self_attn_weights_list.append(self_attn_weights)
            cross_attn_weights_list.append(cross_attn_weights)
        
        x = self.norm(x)
        
        return x, self_attn_weights_list, cross_attn_weights_list
