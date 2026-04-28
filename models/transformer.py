import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .encoder import Encoder
from .decoder import Decoder
import math


class Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, d_ff: int = 2048,
                 n_heads: int = 8, n_layers: int = 6,
                 max_len: int = 5000, pos_encoding: str = 'sinusoidal',
                 dropout: float = 0.1, share_embeddings: bool = True,
                 use_syntax_bias: bool = False):
        super().__init__()
        
        self.d_model = d_model
        self.pos_encoding = pos_encoding
        self.use_syntax_bias = use_syntax_bias
        
        self.encoder = Encoder(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            vocab_size=src_vocab_size,
            max_len=max_len,
            pos_encoding=pos_encoding,
            dropout=dropout,
            use_syntax_bias=use_syntax_bias
        )
        
        self.decoder = Decoder(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            vocab_size=tgt_vocab_size,
            max_len=max_len,
            pos_encoding=pos_encoding,
            dropout=dropout,
            use_syntax_bias=use_syntax_bias
        )
        
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        
        if share_embeddings:
            self.generator.weight = self.decoder.embedding.weight
            if src_vocab_size == tgt_vocab_size:
                self.encoder.embedding.weight = self.decoder.embedding.weight
        
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        self.encoder.embedding.weight.data.mul_(math.sqrt(self.d_model))
        self.decoder.embedding.weight.data.mul_(math.sqrt(self.d_model))
        
    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None,
                syntax_boundaries: Optional[torch.Tensor] = None,
                src_lengths: Optional[torch.Tensor] = None,
                tgt_lengths: Optional[torch.Tensor] = None) -> dict:
        enc_output, enc_attn_weights = self.encoder(
            src, src_mask, syntax_boundaries, src_lengths
        )
        
        dec_output, dec_self_attn_weights, dec_cross_attn_weights = self.decoder(
            tgt, enc_output, src_mask, tgt_mask, syntax_boundaries, tgt_lengths
        )
        
        output = self.generator(dec_output)
        
        return {
            'output': output,
            'enc_attn_weights': enc_attn_weights,
            'dec_self_attn_weights': dec_self_attn_weights,
            'dec_cross_attn_weights': dec_cross_attn_weights
        }
    
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None,
               syntax_boundaries: Optional[torch.Tensor] = None,
               src_lengths: Optional[torch.Tensor] = None) -> tuple:
        return self.encoder(src, src_mask, syntax_boundaries, src_lengths)
    
    def decode(self, tgt: torch.Tensor, enc_output: torch.Tensor,
               src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None,
               syntax_boundaries: Optional[torch.Tensor] = None,
               tgt_lengths: Optional[torch.Tensor] = None) -> tuple:
        return self.decoder(tgt, enc_output, src_mask, tgt_mask, syntax_boundaries, tgt_lengths)


class TransformerConfig:
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, d_ff: int = 2048,
                 n_heads: int = 8, n_layers: int = 6,
                 max_len: int = 5000, pos_encoding: str = 'sinusoidal',
                 dropout: float = 0.1, share_embeddings: bool = True,
                 use_syntax_bias: bool = False):
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.dropout = dropout
        self.share_embeddings = share_embeddings
        self.use_syntax_bias = use_syntax_bias
