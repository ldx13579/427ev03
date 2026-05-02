import yaml
import os
from typing import Dict, Any
from pathlib import Path


class ConfigManager:
    def __init__(self, config_path: str = None):
        self.config = {}
        
        if config_path:
            self.load_config(config_path)
        else:
            self._load_default_config()
            
    def _load_default_config(self):
        self.config = {
            'transformer_version': '1.0.0',
            'data': {
                'source_lang': 'zh',
                'target_lang': 'en',
                'max_seq_len': 128,
                'min_freq': 5,
                'train_file': 'data/train.txt',
                'val_file': 'data/val.txt',
                'test_file': 'data/test.txt',
                'vocab_file': 'data/vocab.pkl'
            },
            'model': {
                'd_model': 512,
                'd_ff': 2048,
                'n_heads': 8,
                'n_layers': 6,
                'dropout': 0.1,
                'pos_encoding': 'sinusoidal',
                'share_embeddings': True
            },
            'training': {
                'batch_size': 32,
                'epochs': 30,
                'learning_rate': 0.0001,
                'warmup_steps': 4000,
                'grad_clip': 1.0,
                'label_smoothing': 0.1,
                'early_stopping_patience': 5
            },
            'pos_encodings': ['sinusoidal', 'learnable', 'rotary'],
            'logging': {
                'log_dir': 'logs',
                'checkpoint_dir': 'checkpoints',
                'log_interval': 100,
                'eval_interval': 1000
            }
        }
        
    def load_config(self, config_path: str):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
            
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self._validate_config()
        
    def _validate_config(self):
        required_keys = ['data', 'model', 'training']
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required config key: {key}")
                
        if 'pos_encoding' in self.config['model']:
            valid_encodings = ['sinusoidal', 'learnable', 'rotary']
            if self.config['model']['pos_encoding'] not in valid_encodings:
                raise ValueError(f"Invalid positional encoding: {self.config['model']['pos_encoding']}. "
                               f"Valid options: {valid_encodings}")
                               
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
                
        return value
        
    def __getitem__(self, key: str) -> Any:
        return self.config.get(key)
        
    def get_model_config(self) -> Dict:
        return self.config.get('model', {})
        
    def get_training_config(self) -> Dict:
        training_config = self.config.get('training', {}).copy()
        training_config.update(self.config.get('model', {}))
        training_config.update(self.config.get('logging', {}))
        return training_config
        
    def get_data_config(self) -> Dict:
        return self.config.get('data', {})
        
    def get_pos_encodings_to_compare(self) -> list:
        return self.config.get('pos_encodings', ['sinusoidal'])
        
    def update(self, key: str, value: Any):
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
            
        config[keys[-1]] = value
        
    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
            
    def __repr__(self) -> str:
        return f"ConfigManager({self.config})"
