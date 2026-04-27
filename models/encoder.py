import torch
import torch.nn as nn
from .layers import MultiHeadAttention, PositionWiseFeedForward, LayerNorm, SublayerConnection
from .positional_encoding import SinusoidalPositionalEncoding, LearnablePositionalEncoding, RotaryPositionalEncoding


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.sublayer1 = SublayerConnection(d_model, dropout)
        self.sublayer2 = SublayerConnection(d_model, dropout)
        self.n_heads = n_heads
        
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None, 
                use_rotary: bool = False, rotary_emb: nn.Module = None) -> tuple:
        x, attn_weights = self.sublayer1(x, lambda x: self.self_attn(x, x, x, mask, use_rotary, rotary_emb))
        x = self.sublayer2(x, self.feed_forward)
        return x, attn_weights


class Encoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int, n_heads: int, d_ff: int,
                 vocab_size: int, max_len: int, pos_encoding: str = 'sinusoidal',
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.pos_encoding_type = pos_encoding
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        if pos_encoding == 'sinusoidal':
            self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len, dropout)
            self.rotary_emb = None
        elif pos_encoding == 'learnable':
            self.pos_encoding = LearnablePositionalEncoding(d_model, max_len, dropout)
            self.rotary_emb = None
        elif pos_encoding == 'rotary':
            self.pos_encoding = None
            self.rotary_emb = RotaryPositionalEncoding(d_model, max_len)
        else:
            raise ValueError(f"Unknown positional encoding type: {pos_encoding}")
        
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) 
            for _ in range(n_layers)
        ])
        
        self.norm = LayerNorm(d_model)
        
    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> tuple:
        x = self.embedding(src)
        
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
        
        attn_weights_list = []
        
        for layer in self.layers:
            x, attn_weights = layer(x, src_mask, 
                                    use_rotary=(self.pos_encoding_type == 'rotary'),
                                    rotary_emb=self.rotary_emb)
            attn_weights_list.append(attn_weights)
        
        x = self.norm(x)
        
        return x, attn_weights_list
