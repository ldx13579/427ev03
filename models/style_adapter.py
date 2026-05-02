import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass


class LightweightAdapter(nn.Module):
    def __init__(self, d_model: int, adapter_dim: int = None, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        if adapter_dim is None:
            adapter_dim = d_model // 4
        self.adapter_dim = adapter_dim
        
        self.down_proj = nn.Linear(d_model, adapter_dim)
        self.up_proj = nn.Linear(adapter_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.xavier_uniform_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        x = self.layer_norm(x)
        
        x = self.down_proj(x)
        x = F.gelu(x)
        x = self.dropout(x)
        
        x = self.up_proj(x)
        x = self.dropout(x)
        
        return x + residual


class StyleGatingModule(nn.Module):
    def __init__(self, d_model: int, num_adapters: int = 3, 
                 style_embedding_dim: int = 256, temperature: float = 1.0,
                 use_content_aware_gating: bool = True,
                 use_adaptive_gate: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_adapters = num_adapters
        self.style_embedding_dim = style_embedding_dim
        self.temperature = temperature
        self.use_content_aware_gating = use_content_aware_gating
        self.use_adaptive_gate = use_adaptive_gate
        
        self.style_to_hidden = nn.Sequential(
            nn.Linear(style_embedding_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Tanh()
        )
        
        self.style_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, num_adapters),
            nn.Softmax(dim=-1)
        )
        
        if use_content_aware_gating:
            self.content_proj = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU()
            )
            
            self.style_content_fusion = nn.Sequential(
                nn.Linear(d_model + d_model // 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, num_adapters),
                nn.Softmax(dim=-1)
            )
            
            self.fusion_weight = nn.Parameter(torch.tensor(0.5))
            
        if use_adaptive_gate:
            self.adaptive_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.Tanh(),
                nn.Linear(d_model, 1),
                nn.Sigmoid()
            )
            
        self.content_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, style_embedding: torch.Tensor, 
                adapter_outputs: List[torch.Tensor],
                original_enc_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = style_embedding.size(0)
        seq_len = original_enc_output.size(1)
        
        if style_embedding.dim() == 2:
            style_embedding = style_embedding.unsqueeze(1)
            
        style_hidden = self.style_to_hidden(style_embedding)
        
        if style_hidden.size(1) == 1:
            style_hidden_expanded = style_hidden.expand(-1, seq_len, -1)
        else:
            style_hidden_expanded = style_hidden
            
        gating_weights = self.style_gate(style_hidden_expanded)
        
        if self.use_content_aware_gating:
            content_features = self.content_proj(original_enc_output)
            
            style_content_concat = torch.cat(
                [style_hidden_expanded, content_features],
                dim=-1
            )
            
            content_aware_weights = self.style_content_fusion(style_content_concat)
            
            fusion_weight = torch.sigmoid(self.fusion_weight)
            gating_weights = (
                fusion_weight * content_aware_weights +
                (1 - fusion_weight) * gating_weights
            )
            
        stacked_adapters = torch.stack(adapter_outputs, dim=-1)
        
        weighted_output = torch.sum(
            stacked_adapters * gating_weights.unsqueeze(-2),
            dim=-1
        )
        
        if self.use_adaptive_gate:
            concat_features = torch.cat(
                [style_hidden_expanded, original_enc_output],
                dim=-1
            )
            adaptive_alpha = self.adaptive_gate(concat_features)
        else:
            adaptive_alpha = self.content_gate(original_enc_output)
            
        content_weights = adaptive_alpha
        
        final_output = (
            content_weights * weighted_output +
            (1 - content_weights) * original_enc_output
        )
        
        return final_output, gating_weights


class StyleTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, max_style_len: int = 20):
        super().__init__()
        self.d_model = d_model
        self.max_style_len = max_style_len
        
        self.style_vocab = nn.Embedding(vocab_size, d_model)
        
        self.pos_encoding = nn.Embedding(max_style_len, d_model)
        
        self.encoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.Tanh(),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.style_tokens = {
            'formal': 0,
            'informal': 1,
            'technical': 2,
            'creative': 3,
            'neutral': 4,
            'simple': 5,
            'detailed': 6,
            'poetic': 7,
            'business': 8,
            'casual': 9
        }
        
    def get_style_id(self, style_str: str) -> int:
        style_str = style_str.lower().strip()
        
        if style_str in self.style_tokens:
            return self.style_tokens[style_str]
            
        for key in self.style_tokens:
            if key in style_str or style_str in key:
                return self.style_tokens[key]
                
        return self.style_tokens['neutral']
        
    def forward(self, style_input) -> torch.Tensor:
        if isinstance(style_input, str):
            style_ids = torch.tensor([[self.get_style_id(style_input)]], 
                                    device=self.style_vocab.weight.device)
        elif isinstance(style_input, int):
            style_ids = torch.tensor([[style_input]], 
                                    device=self.style_vocab.weight.device)
        elif isinstance(style_input, torch.Tensor):
            if style_input.dim() == 1:
                style_ids = style_input.unsqueeze(1)
            else:
                style_ids = style_input
        else:
            raise ValueError(f"Unsupported style input type: {type(style_input)}")
            
        batch_size, seq_len = style_ids.shape
        
        positions = torch.arange(seq_len, device=style_ids.device).unsqueeze(0)
        positions = positions.expand(batch_size, -1)
        positions = torch.clamp(positions, 0, self.max_style_len - 1)
        
        token_emb = self.style_vocab(style_ids)
        pos_emb = self.pos_encoding(positions)
        
        style_emb = token_emb + pos_emb
        
        style_emb = self.encoder(style_emb)
        
        style_emb = style_emb.mean(dim=1)
        
        return style_emb


class StyleAdapterModule(nn.Module):
    def __init__(self, d_model: int, num_adapters: int = 3,
                 style_embedding_dim: int = 256, adapter_dim: int = None,
                 vocab_size: int = 20, max_style_len: int = 20):
        super().__init__()
        self.d_model = d_model
        self.num_adapters = num_adapters
        self.style_embedding_dim = style_embedding_dim
        
        self.adapters = nn.ModuleList([
            LightweightAdapter(d_model, adapter_dim) 
            for _ in range(num_adapters)
        ])
        
        self.gating = StyleGatingModule(
            d_model, num_adapters, style_embedding_dim
        )
        
        self.style_encoder = StyleTextEncoder(
            vocab_size, style_embedding_dim, max_style_len
        )
        
        self.style_names = ['formal', 'informal', 'technical']
        
    def forward(self, enc_output: torch.Tensor, 
                style_input=None,
                style_embedding: Optional[torch.Tensor] = None,
                return_weights: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if style_embedding is None and style_input is not None:
            style_embedding = self.style_encoder(style_input)
            
        if style_embedding is None:
            style_embedding = torch.zeros(
                enc_output.size(0), self.style_embedding_dim,
                device=enc_output.device
            )
            
        adapter_outputs = [adapter(enc_output) for adapter in self.adapters]
        
        final_output, gating_weights = self.gating(
            style_embedding, adapter_outputs, enc_output
        )
        
        if return_weights:
            return final_output, gating_weights
        return final_output, None
        
    def get_style_embedding(self, style_str: str) -> torch.Tensor:
        return self.style_encoder(style_str)


@dataclass
class StyleConfig:
    style_name: str
    description: str
    style_id: int
    expected_length_bias: float = 1.0


PREDEFINED_STYLES = {
    'formal': StyleConfig(
        style_name='formal',
        description='正式、礼貌的翻译风格',
        style_id=0,
        expected_length_bias=1.2
    ),
    'informal': StyleConfig(
        style_name='informal',
        description='非正式、口语化的翻译风格',
        style_id=1,
        expected_length_bias=0.9
    ),
    'technical': StyleConfig(
        style_name='technical',
        description='技术、专业的翻译风格',
        style_id=2,
        expected_length_bias=1.3
    ),
    'creative': StyleConfig(
        style_name='creative',
        description='创意、文学性的翻译风格',
        style_id=3,
        expected_length_bias=1.1
    ),
    'neutral': StyleConfig(
        style_name='neutral',
        description='中性、平衡的翻译风格',
        style_id=4,
        expected_length_bias=1.0
    ),
    'simple': StyleConfig(
        style_name='simple',
        description='简单、易懂的翻译风格',
        style_id=5,
        expected_length_bias=0.8
    ),
    'detailed': StyleConfig(
        style_name='detailed',
        description='详细、完整的翻译风格',
        style_id=6,
        expected_length_bias=1.4
    ),
    'poetic': StyleConfig(
        style_name='poetic',
        description='诗意、优美的翻译风格',
        style_id=7,
        expected_length_bias=1.05
    ),
    'business': StyleConfig(
        style_name='business',
        description='商务、专业的翻译风格',
        style_id=8,
        expected_length_bias=1.15
    ),
    'casual': StyleConfig(
        style_name='casual',
        description='随意、轻松的翻译风格',
        style_id=9,
        expected_length_bias=0.95
    )
}


def get_style_config(style_name: str) -> StyleConfig:
    style_name = style_name.lower().strip()
    if style_name in PREDEFINED_STYLES:
        return PREDEFINED_STYLES[style_name]
    
    for key in PREDEFINED_STYLES:
        if key in style_name or style_name in key:
            return PREDEFINED_STYLES[key]
            
    return PREDEFINED_STYLES['neutral']
