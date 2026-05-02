import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .encoder import Encoder
from .decoder import Decoder
from .style_adapter import StyleAdapterModule, get_style_config
import math


class Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, d_ff: int = 2048,
                 n_heads: int = 8, n_layers: int = 6,
                 max_len: int = 5000, pos_encoding: str = 'sinusoidal',
                 dropout: float = 0.1, share_embeddings: bool = True,
                 use_syntax_bias: bool = False,
                 use_style_adapter: bool = False,
                 num_style_adapters: int = 3,
                 style_embedding_dim: int = 256,
                 style_vocab_size: int = 20):
        super().__init__()
        
        self.d_model = d_model
        self.pos_encoding = pos_encoding
        self.use_syntax_bias = use_syntax_bias
        self.use_style_adapter = use_style_adapter
        self.num_style_adapters = num_style_adapters
        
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
        
        if use_style_adapter:
            self.style_adapter = StyleAdapterModule(
                d_model=d_model,
                num_adapters=num_style_adapters,
                style_embedding_dim=style_embedding_dim,
                vocab_size=style_vocab_size
            )
        else:
            self.style_adapter = None
        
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
                tgt_lengths: Optional[torch.Tensor] = None,
                style_input=None,
                style_embedding: Optional[torch.Tensor] = None,
                return_style_weights: bool = False) -> dict:
        enc_output, enc_attn_weights = self.encoder(
            src, src_mask, syntax_boundaries, src_lengths
        )
        
        style_weights = None
        if self.use_style_adapter and (style_input is not None or style_embedding is not None):
            enc_output, style_weights = self.style_adapter(
                enc_output, style_input, style_embedding, return_weights=True
            )
        
        dec_output, dec_self_attn_weights, dec_cross_attn_weights = self.decoder(
            tgt, enc_output, src_mask, tgt_mask, syntax_boundaries, tgt_lengths
        )
        
        output = self.generator(dec_output)
        
        result = {
            'output': output,
            'enc_attn_weights': enc_attn_weights,
            'dec_self_attn_weights': dec_self_attn_weights,
            'dec_cross_attn_weights': dec_cross_attn_weights
        }
        
        if style_weights is not None:
            result['style_weights'] = style_weights
            
        return result
    
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None,
               syntax_boundaries: Optional[torch.Tensor] = None,
               src_lengths: Optional[torch.Tensor] = None,
               style_input=None,
               style_embedding: Optional[torch.Tensor] = None,
               return_style_weights: bool = False) -> Tuple[torch.Tensor, ...]:
        enc_output, enc_attn_weights = self.encoder(
            src, src_mask, syntax_boundaries, src_lengths
        )
        
        style_weights = None
        if self.use_style_adapter and (style_input is not None or style_embedding is not None):
            enc_output, style_weights = self.style_adapter(
                enc_output, style_input, style_embedding, return_weights=True
            )
            
        if return_style_weights and style_weights is not None:
            return enc_output, enc_attn_weights, style_weights
        return enc_output, enc_attn_weights
    
    def decode(self, tgt: torch.Tensor, enc_output: torch.Tensor,
               src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None,
               syntax_boundaries: Optional[torch.Tensor] = None,
               tgt_lengths: Optional[torch.Tensor] = None) -> tuple:
        return self.decoder(tgt, enc_output, src_mask, tgt_mask, syntax_boundaries, tgt_lengths)
    
    def get_style_embedding(self, style_str: str) -> torch.Tensor:
        if not self.use_style_adapter:
            raise ValueError("Style adapter is not enabled. Set use_style_adapter=True in constructor.")
        return self.style_adapter.get_style_embedding(style_str)
    
    def get_style_config(self, style_name: str):
        return get_style_config(style_name)


class TransformerConfig:
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 d_model: int = 512, d_ff: int = 2048,
                 n_heads: int = 8, n_layers: int = 6,
                 max_len: int = 5000, pos_encoding: str = 'sinusoidal',
                 dropout: float = 0.1, share_embeddings: bool = True,
                 use_syntax_bias: bool = False,
                 use_style_adapter: bool = False,
                 num_style_adapters: int = 3,
                 style_embedding_dim: int = 256,
                 style_vocab_size: int = 20):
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
        self.use_style_adapter = use_style_adapter
        self.num_style_adapters = num_style_adapters
        self.style_embedding_dim = style_embedding_dim
        self.style_vocab_size = style_vocab_size
