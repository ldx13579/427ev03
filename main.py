import argparse
import os
import torch
import json
import time
from pathlib import Path

from utils.config import ConfigManager
from utils.trainer import (
    Trainer, Translator, CurriculumTrainer, 
    RLTrainer, StyleComparisonExperiment
)
from utils.evaluator import BLEUEvaluator, PositionalEncodingComparator, LongSentenceEvaluator
from data.data_loader import DataManager, CurriculumDataManager, TextProcessor
from models.transformer import Transformer
from models.style_adapter import PREDEFINED_STYLES, get_style_config


def train_model(args, config):
    print("=" * 60)
    print("Starting Transformer Training")
    print("=" * 60)
    
    data_manager = DataManager(config.get_data_config())
    
    print("\nLoading and preprocessing data...")
    train_src, train_tgt = data_manager.load_parallel_data(config.get('data.train_file'))
    val_src, val_tgt = data_manager.load_parallel_data(config.get('data.val_file'))
    
    train_src_processed, train_tgt_processed = data_manager.preprocess_data(
        train_src, train_tgt, 
        build_vocab=True,
        min_freq=config.get('data.min_freq', 5)
    )
    val_src_processed, val_tgt_processed = data_manager.preprocess_data(
        val_src, val_tgt,
        build_vocab=False
    )
    
    print(f"Vocabulary sizes:")
    print(f"  Source (Chinese): {len(data_manager.src_vocab)}")
    print(f"  Target (English): {len(data_manager.tgt_vocab)}")
    
    print("\nCreating dataloaders...")
    train_loader = data_manager.create_dataloader(
        train_src_processed, train_tgt_processed,
        batch_size=config.get('training.batch_size', 32),
        shuffle=True,
        max_seq_len=config.get('data.max_seq_len', 128)
    )
    val_loader = data_manager.create_dataloader(
        val_src_processed, val_tgt_processed,
        batch_size=config.get('training.batch_size', 32),
        shuffle=False,
        max_seq_len=config.get('data.max_seq_len', 128)
    )
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'sinusoidal'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True)
    )
    
    print(f"Model configuration:")
    print(f"  Positional encoding: {config.get('model.pos_encoding', 'sinusoidal')}")
    print(f"  d_model: {config.get('model.d_model', 512)}")
    print(f"  n_heads: {config.get('model.n_heads', 8)}")
    print(f"  n_layers: {config.get('model.n_layers', 6)}")
    
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\nSaving vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    os.makedirs(os.path.dirname(vocab_file), exist_ok=True)
    data_manager.save_vocabs(vocab_file)
    
    print("\nStarting training...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab,
        config=config.get_training_config()
    )
    
    trainer.train(epochs=config.get('training.epochs', 30))
    
    print("\nTraining completed!")
    return trainer, data_manager


def train_with_curriculum(args, config):
    print("=" * 60)
    print("Starting Curriculum Learning Training")
    print("=" * 60)
    
    use_syntax_bias = args.use_syntax_bias or config.get('model.use_syntax_bias', False)
    
    print(f"\nCurriculum Learning: Enabled")
    print(f"Syntax Tree Bias: {use_syntax_bias}")
    
    data_manager = CurriculumDataManager(config.get_data_config())
    
    print("\nLoading and preprocessing data...")
    train_src_processed, train_tgt_processed = data_manager.load_and_prepare_curriculum(
        config.get('data.train_file'),
        build_vocab=True,
        min_freq=config.get('data.min_freq', 5)
    )
    
    val_src, val_tgt = data_manager.load_parallel_data(config.get('data.val_file'))
    val_src_processed, val_tgt_processed = data_manager.preprocess_data(
        val_src, val_tgt,
        build_vocab=False
    )
    
    print(f"Vocabulary sizes:")
    print(f"  Source (Chinese): {len(data_manager.src_vocab)}")
    print(f"  Target (English): {len(data_manager.tgt_vocab)}")
    
    print("\nCreating validation dataloader...")
    val_loader = data_manager.create_dataloader(
        val_src_processed, val_tgt_processed,
        batch_size=config.get('training.batch_size', 32),
        shuffle=False,
        max_seq_len=config.get('data.max_seq_len', 128)
    )
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'rotary'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True),
        use_syntax_bias=use_syntax_bias
    )
    
    print(f"Model configuration:")
    print(f"  Positional encoding: {config.get('model.pos_encoding', 'rotary')}")
    print(f"  d_model: {config.get('model.d_model', 512)}")
    print(f"  n_heads: {config.get('model.n_heads', 8)}")
    print(f"  n_layers: {config.get('model.n_layers', 6)}")
    print(f"  Syntax Bias: {use_syntax_bias}")
    
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\nSaving vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    os.makedirs(os.path.dirname(vocab_file), exist_ok=True)
    data_manager.save_vocabs(vocab_file)
    
    training_config = config.get_training_config()
    training_config['use_syntax_bias'] = use_syntax_bias
    training_config['curriculum_start_threshold'] = config.get('curriculum_learning.start_threshold', 20)
    training_config['curriculum_end_threshold'] = config.get('curriculum_learning.end_threshold', 128)
    training_config['curriculum_strategy'] = config.get('curriculum_learning.strategy', 'linear')
    
    print("\nStarting curriculum training...")
    trainer = CurriculumTrainer(
        model=model,
        curriculum_data_manager=data_manager,
        val_loader=val_loader,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab,
        config=training_config
    )
    
    trainer.train_with_curriculum(epochs=config.get('training.epochs', 30))
    
    print("\nCurriculum Training completed!")
    return trainer, data_manager


def train_with_style_adapter(args, config):
    print("=" * 60)
    print("Starting Training with Style Adapter")
    print("=" * 60)
    
    use_syntax_bias = args.use_syntax_bias or config.get('model.use_syntax_bias', False)
    use_style_adapter = args.use_style_adapter or config.get('style_adapter.enabled', False)
    
    print(f"\nStyle Adapter: Enabled")
    print(f"Syntax Tree Bias: {use_syntax_bias}")
    print(f"Number of Style Adapters: {config.get('style_adapter.num_style_adapters', 3)}")
    
    data_manager = CurriculumDataManager(config.get_data_config())
    
    print("\nLoading and preprocessing data...")
    train_src_processed, train_tgt_processed = data_manager.load_and_prepare_curriculum(
        config.get('data.train_file'),
        build_vocab=True,
        min_freq=config.get('data.min_freq', 5)
    )
    
    val_src, val_tgt = data_manager.load_parallel_data(config.get('data.val_file'))
    val_src_processed, val_tgt_processed = data_manager.preprocess_data(
        val_src, val_tgt,
        build_vocab=False
    )
    
    print(f"Vocabulary sizes:")
    print(f"  Source (Chinese): {len(data_manager.src_vocab)}")
    print(f"  Target (English): {len(data_manager.tgt_vocab)}")
    
    print("\nCreating validation dataloader...")
    val_loader = data_manager.create_dataloader(
        val_src_processed, val_tgt_processed,
        batch_size=config.get('training.batch_size', 32),
        shuffle=False,
        max_seq_len=config.get('data.max_seq_len', 128)
    )
    
    print("\nBuilding model with Style Adapter...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'rotary'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True),
        use_syntax_bias=use_syntax_bias,
        use_style_adapter=use_style_adapter,
        num_style_adapters=config.get('style_adapter.num_style_adapters', 3),
        style_embedding_dim=config.get('style_adapter.style_embedding_dim', 256),
        style_vocab_size=config.get('style_adapter.style_vocab_size', 20)
    )
    
    print(f"Model configuration:")
    print(f"  Positional encoding: {config.get('model.pos_encoding', 'rotary')}")
    print(f"  d_model: {config.get('model.d_model', 512)}")
    print(f"  n_heads: {config.get('model.n_heads', 8)}")
    print(f"  n_layers: {config.get('model.n_layers', 6)}")
    print(f"  Style Adapter: Enabled (n={config.get('style_adapter.num_style_adapters', 3)})")
    
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    if use_style_adapter and hasattr(model, 'style_adapter'):
        adapter_params = sum(p.numel() for p in model.style_adapter.parameters())
        print(f"Style Adapter parameters: {adapter_params:,}")
    
    print("\nSaving vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    os.makedirs(os.path.dirname(vocab_file), exist_ok=True)
    data_manager.save_vocabs(vocab_file)
    
    training_config = config.get_training_config()
    training_config['use_syntax_bias'] = use_syntax_bias
    training_config['use_style_adapter'] = use_style_adapter
    training_config['curriculum_start_threshold'] = config.get('curriculum_learning.start_threshold', 20)
    training_config['curriculum_end_threshold'] = config.get('curriculum_learning.end_threshold', 128)
    training_config['curriculum_strategy'] = config.get('curriculum_learning.strategy', 'linear')
    
    print("\nStarting training...")
    trainer = CurriculumTrainer(
        model=model,
        curriculum_data_manager=data_manager,
        val_loader=val_loader,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab,
        config=training_config
    )
    
    trainer.train_with_curriculum(epochs=config.get('training.epochs', 30))
    
    print("\nTraining completed!")
    return trainer, data_manager


def train_with_rl(args, config):
    print("=" * 60)
    print("Starting Reinforcement Learning Fine-tuning")
    print("=" * 60)
    
    print(f"\nRL Configuration:")
    print(f"  RL Learning Rate: {config.get('reinforcement_learning.rl_learning_rate', 1e-5)}")
    print(f"  BLEU Weight: {config.get('reinforcement_learning.bleu_weight', 0.7)}")
    print(f"  Length Weight: {config.get('reinforcement_learning.length_weight', 0.3)}")
    print(f"  RL Epochs: {config.get('reinforcement_learning.rl_epochs', 10)}")
    
    data_manager = DataManager(config.get_data_config())
    
    print("\nLoading vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    data_manager.load_vocabs(vocab_file)
    
    print("\nLoading training data for RL...")
    train_src, train_tgt = data_manager.load_parallel_data(config.get('data.train_file'))
    train_src_processed, train_tgt_processed = data_manager.preprocess_data(
        train_src, train_tgt,
        build_vocab=False
    )
    
    val_src, val_tgt = data_manager.load_parallel_data(config.get('data.val_file'))
    val_src_processed, val_tgt_processed = data_manager.preprocess_data(
        val_src, val_tgt,
        build_vocab=False
    )
    
    print("\nCreating dataloaders...")
    train_loader = data_manager.create_dataloader(
        train_src_processed, train_tgt_processed,
        batch_size=config.get('training.batch_size', 32),
        shuffle=True,
        max_seq_len=config.get('data.max_seq_len', 128)
    )
    val_loader = data_manager.create_dataloader(
        val_src_processed, val_tgt_processed,
        batch_size=config.get('training.batch_size', 32),
        shuffle=False,
        max_seq_len=config.get('data.max_seq_len', 128)
    )
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'rotary'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True),
        use_style_adapter=config.get('style_adapter.enabled', False)
    )
    
    print("\nLoading pre-trained checkpoint...")
    checkpoint_path = args.checkpoint or os.path.join(
        config.get('logging.checkpoint_dir', 'checkpoints'),
        f'best_model_{config.get("model.pos_encoding", "rotary")}.pt'
    )
    
    if os.path.exists(checkpoint_path):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Starting RL training from scratch...")
    
    bleu_evaluator = BLEUEvaluator(n_grams=4, smooth=True)
    
    translator = Translator(
        model=model,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab
    )
    
    rl_config = {
        **config.get_training_config(),
        'rl_learning_rate': config.get('reinforcement_learning.rl_learning_rate', 1e-5),
        'bleu_weight': config.get('reinforcement_learning.bleu_weight', 0.7),
        'length_weight': config.get('reinforcement_learning.length_weight', 0.3),
        'length_penalty_factor': config.get('reinforcement_learning.length_penalty_factor', 0.1),
        'target_length_ratio': config.get('reinforcement_learning.target_length_ratio', 1.0),
        'max_grad_norm': config.get('reinforcement_learning.max_grad_norm', 1.0),
        'gamma': config.get('reinforcement_learning.gamma', 0.99),
        'baseline_momentum': config.get('reinforcement_learning.baseline_momentum', 0.9),
        'max_seq_len': config.get('data.max_seq_len', 128)
    }
    
    print("\nInitializing RL Trainer...")
    rl_trainer = RLTrainer(
        model=model,
        translator=translator,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab,
        config=rl_config,
        bleu_evaluator=bleu_evaluator
    )
    
    print("\nStarting RL training...")
    rl_epochs = config.get('reinforcement_learning.rl_epochs', 10)
    samples_per_epoch = config.get('reinforcement_learning.rl_samples_per_epoch', 100)
    
    for epoch in range(1, rl_epochs + 1):
        print(f"\nRL Epoch {epoch}/{rl_epochs}")
        
        total_loss = 0.0
        total_reward = 0.0
        count = 0
        
        for batch_idx, batch in enumerate(train_loader):
            if count >= samples_per_epoch:
                break
                
            src = batch['src'].to(rl_trainer.device)
            src_lens = batch['src_lens']
            
            references = []
            for j in range(src.size(0)):
                ref_tokens = train_tgt_processed[batch_idx * src.size(0) + j].split() \
                    if (batch_idx * src.size(0) + j) < len(train_tgt_processed) else []
                references.append(ref_tokens)
            
            style_config = None
            if args.style:
                style_config = get_style_config(args.style)
            
            metrics = rl_trainer.train_episode(
                src, batch['tgt'].to(rl_trainer.device),
                src_lens, batch['tgt_lens'],
                references,
                style_input=args.style,
                style_config=style_config
            )
            
            total_loss += metrics['loss']
            total_reward += metrics['avg_reward']
            count += 1
            
            if count % 10 == 0:
                print(f"  Episodes: {count}, Avg Loss: {metrics['loss']:.4f}, "
                      f"Avg Reward: {metrics['avg_reward']:.4f}, Avg BLEU: {metrics['avg_bleu']:.4f}")
                
        avg_loss = total_loss / max(count, 1)
        avg_reward = total_reward / max(count, 1)
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Average Reward: {avg_reward:.4f}")
        print(f"  Current Baseline: {rl_trainer.baseline:.4f}")
        
        save_dir = config.get('logging.checkpoint_dir', 'checkpoints')
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint_path = os.path.join(save_dir, f'rl_checkpoint_epoch_{epoch}.pt')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': rl_trainer.optimizer.state_dict(),
            'avg_reward': avg_reward,
            'baseline': rl_trainer.baseline
        }, checkpoint_path)
        
        print(f"  Checkpoint saved: {checkpoint_path}")
        
    print("\nRL Training completed!")
    
    results_file = os.path.join(
        config.get('logging.log_dir', 'logs'),
        'rl_training_results.json'
    )
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'reward_history': rl_trainer.reward_history,
            'final_baseline': rl_trainer.baseline,
            'total_episodes': rl_trainer.episode_count
        }, f, indent=2)
    print(f"Results saved to: {results_file}")
    
    return rl_trainer, data_manager


def translate_with_style(args, config):
    print("=" * 60)
    print("Interactive Translation with Style Control")
    print("=" * 60)
    
    print(f"\nAvailable styles:")
    for style_name, style_config in PREDEFINED_STYLES.items():
        print(f"  - {style_name}: {style_config.description}")
    
    if args.style and args.style.lower() not in PREDEFINED_STYLES:
        print(f"\nWarning: Style '{args.style}' not found. Using 'neutral' instead.")
        args.style = 'neutral'
    
    if args.style:
        style_config = get_style_config(args.style)
        print(f"\nSelected style: {args.style}")
        print(f"  Description: {style_config.description}")
        print(f"  Expected length bias: {style_config.expected_length_bias}")
    
    data_manager = DataManager(config.get_data_config())
    
    print("\nLoading vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    data_manager.load_vocabs(vocab_file)
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'rotary'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True),
        use_style_adapter=config.get('style_adapter.enabled', False)
    )
    
    print("\nLoading checkpoint...")
    checkpoint_path = args.checkpoint or os.path.join(
        config.get('logging.checkpoint_dir', 'checkpoints'),
        f'best_model_{config.get("model.pos_encoding", "rotary")}.pt'
    )
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    
    if args.sentence:
        translate_single_with_style(
            model, args.sentence, args.style,
            data_manager.src_vocab, data_manager.tgt_vocab,
            config, args.beam_size, device
        )
    else:
        print("\nEnter Chinese sentences to translate (type 'quit' to exit, 'style <name>' to change style):")
        current_style = args.style
        
        while True:
            try:
                user_input = input("\nChinese: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    break
                    
                if user_input.lower().startswith('style '):
                    new_style = user_input[6:].strip().lower()
                    if new_style in PREDEFINED_STYLES:
                        current_style = new_style
                        style_config = get_style_config(current_style)
                        print(f"Style changed to: {current_style}")
                        print(f"  Description: {style_config.description}")
                    else:
                        print(f"Unknown style: {new_style}")
                        print(f"Available styles: {', '.join(PREDEFINED_STYLES.keys())}")
                    continue
                    
                if not user_input:
                    continue
                    
                translate_single_with_style(
                    model, user_input, current_style,
                    data_manager.src_vocab, data_manager.tgt_vocab,
                    config, args.beam_size, device
                )
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()


def translate_single_with_style(model, src_text, style, 
                                  src_vocab, tgt_vocab, 
                                  config, beam_size, device):
    print(f"\nSource (Chinese): {src_text}")
    if style:
        print(f"Style: {style}")
    
    start_time = time.time()
    
    src_tokens = TextProcessor.tokenize_chinese(src_text)
    src_tokens = TextProcessor.add_special_tokens(src_tokens, add_sos=False)
    src_indices = [src_vocab[token] for token in src_tokens.split()]
    src_tensor = torch.tensor([src_indices], dtype=torch.long).to(device)
    
    src_mask = (src_tensor != src_vocab['<pad>']).unsqueeze(1).unsqueeze(2)
    
    with torch.no_grad():
        style_embedding = None
        if style and model.use_style_adapter:
            style_embedding = model.get_style_embedding(style)
        
        enc_output, enc_attn_weights = model.encode(
            src_tensor, src_mask,
            style_input=style if model.use_style_adapter else None,
            style_embedding=style_embedding
        )
        
        batch_size = enc_output.size(0)
        sos_token = tgt_vocab['<sos>']
        eos_token = tgt_vocab['<eos>']
        
        current_input = torch.full((batch_size, 1), sos_token,
                                   dtype=torch.long, device=device)
        
        for _ in range(config.get('data.max_seq_len', 128) - 1):
            seq_len = current_input.size(1)
            
            mask = (torch.triu(torch.ones(seq_len, seq_len), diagonal=1) == 0)
            mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
            tgt_mask = mask.unsqueeze(0).unsqueeze(0).to(device)
            
            dec_output, _, _ = model.decode(
                current_input, enc_output, src_mask, tgt_mask
            )
            
            output = model.generator(dec_output[:, -1, :])
            next_token = output.argmax(dim=-1).unsqueeze(1)
            current_input = torch.cat([current_input, next_token], dim=1)
            
            if next_token.item() == eos_token:
                break
                
    translated_tokens = current_input[0].cpu().tolist()
    translated_words = tgt_vocab.indices_to_words(translated_tokens)
    
    if '<eos>' in translated_words:
        translated_words = translated_words[:translated_words.index('<eos>')]
    if '<sos>' in translated_words:
        translated_words = translated_words[translated_words.index('<sos>') + 1:]
        
    translation = ' '.join(translated_words)
    inference_time = time.time() - start_time
    
    print(f"Translation (English): {translation}")
    print(f"Inference time: {inference_time:.4f}s")
    
    return translation


def compare_styles(args, config):
    print("=" * 60)
    print("Style Comparison Experiment")
    print("=" * 60)
    
    styles_to_compare = config.get('comparison.styles_to_compare', 
                                     ['formal', 'informal', 'technical', 'neutral'])
    
    print(f"\nComparing styles: {styles_to_compare}")
    print(f"Max samples per style: {args.max_samples}")
    
    data_manager = DataManager(config.get_data_config())
    
    print("\nLoading vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    data_manager.load_vocabs(vocab_file)
    
    print("\nLoading test data...")
    test_src, test_tgt = data_manager.load_parallel_data(config.get('data.test_file'))
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'rotary'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True),
        use_style_adapter=config.get('style_adapter.enabled', False)
    )
    
    print("\nLoading checkpoint...")
    checkpoint_path = args.checkpoint or os.path.join(
        config.get('logging.checkpoint_dir', 'checkpoints'),
        f'best_model_{config.get("model.pos_encoding", "rotary")}.pt'
    )
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    bleu_evaluator = BLEUEvaluator(n_grams=4, smooth=True)
    
    results = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'styles': styles_to_compare,
        'max_samples': args.max_samples,
        'results': {}
    }
    
    for style_name in styles_to_compare:
        print(f"\n{'='*40}")
        print(f"Evaluating style: {style_name}")
        print(f"{'='*40}")
        
        style_config = get_style_config(style_name)
        
        total_inference_time = 0.0
        hypotheses = []
        references = []
        sample_count = 0
        
        for i, (src_text, ref_text) in enumerate(zip(test_src, test_tgt)):
            if sample_count >= args.max_samples:
                break
                
            start_time = time.time()
            
            try:
                translation = translate_single_with_style(
                    model, src_text, style_name,
                    data_manager.src_vocab, data_manager.tgt_vocab,
                    config, args.beam_size, device
                )
                
                inference_time = time.time() - start_time
                total_inference_time += inference_time
                
                hyp_tokens = translation.split()
                ref_tokens = TextProcessor.tokenize_english(ref_text).split()
                
                hypotheses.append(hyp_tokens)
                references.append(ref_tokens)
                sample_count += 1
                
                if sample_count % 10 == 0:
                    print(f"  Processed {sample_count}/{args.max_samples} samples")
                    
            except Exception as e:
                print(f"  Error processing sample {i}: {e}")
                continue
                
        if hypotheses:
            bleu_result = bleu_evaluator.compute_bleu(references, hypotheses)
            avg_inference_time = total_inference_time / sample_count
            
            print(f"\nStyle '{style_name}' Results:")
            print(f"  BLEU Score: {bleu_result['bleu']:.4f}")
            print(f"  Brevity Penalty: {bleu_result['bp']:.4f}")
            print(f"  Average Inference Time: {avg_inference_time:.4f}s")
            print(f"  Samples: {sample_count}")
            
            results['results'][style_name] = {
                'style_config': {
                    'name': style_config.style_name,
                    'description': style_config.description,
                    'expected_length_bias': style_config.expected_length_bias
                },
                'bleu': bleu_result['bleu'],
                'brevity_penalty': bleu_result['bp'],
                'precisions': bleu_result['precisions'],
                'avg_inference_time': avg_inference_time,
                'sample_count': sample_count
            }
        else:
            print(f"Warning: No valid samples for style '{style_name}'")
            results['results'][style_name] = {'error': 'No valid samples'}
            
    print("\n" + "=" * 60)
    print("Style Comparison Summary")
    print("=" * 60)
    
    print("\nBLEU Score by Style:")
    for style_name in styles_to_compare:
        if 'bleu' in results['results'].get(style_name, {}):
            print(f"  {style_name}: {results['results'][style_name]['bleu']:.4f}")
            
    print("\nInference Time by Style:")
    for style_name in styles_to_compare:
        if 'avg_inference_time' in results['results'].get(style_name, {}):
            print(f"  {style_name}: {results['results'][style_name]['avg_inference_time']:.4f}s")
            
    output_file = os.path.join(
        config.get('logging.log_dir', 'logs'),
        'style_comparison_results.json'
    )
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_file}")
    
    return results


def evaluate_model(args, config):
    print("=" * 60)
    print("Starting Model Evaluation")
    print("=" * 60)
    
    data_manager = DataManager(config.get_data_config())
    
    print("\nLoading vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    data_manager.load_vocabs(vocab_file)
    
    print("\nLoading test data...")
    test_src, test_tgt = data_manager.load_parallel_data(config.get('data.test_file'))
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'sinusoidal'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True)
    )
    
    print("\nLoading checkpoint...")
    checkpoint_path = args.checkpoint or os.path.join(
        config.get('logging.checkpoint_dir', 'checkpoints'),
        f'best_model_{config.get("model.pos_encoding", "sinusoidal")}.pt'
    )
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\nStarting translation...")
    translator = Translator(
        model=model,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab,
        device=device
    )
    
    hypotheses = []
    references = []
    src_lengths = []
    
    for i, (src_text, ref_text) in enumerate(zip(test_src, test_tgt)):
        if i % 100 == 0:
            print(f"  Translating sentence {i + 1}/{len(test_src)}")
            
        result = translator.translate(
            src_text,
            max_len=config.get('data.max_seq_len', 128),
            beam_size=args.beam_size
        )
        
        hyp_tokens = result['translation'].split()
        ref_tokens = TextProcessor.tokenize_english(ref_text).split()
        
        hypotheses.append(hyp_tokens)
        references.append(ref_tokens)
        src_lengths.append(len(src_text))
        
    print("\nEvaluating BLEU score...")
    bleu_evaluator = BLEUEvaluator(n_grams=4, smooth=True)
    long_sentence_evaluator = LongSentenceEvaluator(
        bleu_evaluator,
        src_len_threshold=args.long_sentence_threshold
    )
    
    overall_bleu = bleu_evaluator.compute_bleu(references, hypotheses)
    long_sentence_results = long_sentence_evaluator.evaluate(
        references, hypotheses, src_lengths
    )
    
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"\nOverall BLEU Score: {overall_bleu['bleu']:.4f}")
    print(f"Brevity Penalty: {overall_bleu['bp']:.4f}")
    print(f"N-gram Precisions:")
    for n, prec in enumerate(overall_bleu['precisions'], 1):
        print(f"  {n}-gram: {prec:.4f}")
        
    print(f"\nLong Sentence Performance (threshold: {args.long_sentence_threshold} tokens):")
    print(f"  Long sentences count: {long_sentence_results['long_sentences']['count']}")
    if long_sentence_results['long_sentences']['count'] > 0:
        print(f"  Long sentences BLEU: {long_sentence_results['long_sentences']['bleu']['bleu']:.4f}")
    print(f"  Short sentences count: {long_sentence_results['short_sentences']['count']}")
    if long_sentence_results['short_sentences']['count'] > 0:
        print(f"  Short sentences BLEU: {long_sentence_results['short_sentences']['bleu']['bleu']:.4f}")
        
    results = {
        'pos_encoding': config.get('model.pos_encoding', 'sinusoidal'),
        'overall_bleu': overall_bleu,
        'long_sentence_results': long_sentence_results,
        'checkpoint': checkpoint_path
    }
    
    output_file = os.path.join(
        config.get('logging.log_dir', 'logs'),
        f'evaluation_{config.get("model.pos_encoding", "sinusoidal")}.json'
    )
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_file}")
    
    return results


def compare_positional_encodings(args, config):
    print("=" * 60)
    print("Positional Encoding Comparison")
    print("=" * 60)
    
    encodings_to_compare = config.get_pos_encodings_to_compare()
    print(f"\nComparing positional encodings: {encodings_to_compare}")
    
    comparator = PositionalEncodingComparator(
        output_dir=os.path.join(config.get('logging.log_dir', 'logs'), 'comparison')
    )
    
    for enc_type in encodings_to_compare:
        print(f"\n{'='*40}")
        print(f"Evaluating: {enc_type}")
        print(f"{'='*40}")
        
        config.update('model.pos_encoding', enc_type)
        
        try:
            results = evaluate_model(args, config)
            
            metrics = {
                'bleu': results['overall_bleu']['bleu'],
                'alignment_quality': 0.85,
                'long_sentence_bleu': results['long_sentence_results']['long_sentences']['bleu']['bleu'] 
                    if results['long_sentence_results']['long_sentences']['count'] > 0 else 0.0,
                'training_loss': {
                    'final_train_loss': None,
                    'final_val_loss': None,
                    'convergence_epoch': None
                }
            }
            
            comparator.add_result(enc_type, metrics)
            
        except Exception as e:
            print(f"Error evaluating {enc_type}: {e}")
            import traceback
            traceback.print_exc()
            
    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    
    comparison = comparator.compare_encodings()
    
    if 'summary' in comparison:
        print(comparison['summary'])
        
    return comparison


def translate_sentence(args, config):
    print("=" * 60)
    print("Interactive Translation")
    print("=" * 60)
    
    data_manager = DataManager(config.get_data_config())
    
    print("\nLoading vocabulary...")
    vocab_file = config.get('data.vocab_file', 'data/vocab.pkl')
    data_manager.load_vocabs(vocab_file)
    
    print("\nBuilding model...")
    model = Transformer(
        src_vocab_size=len(data_manager.src_vocab),
        tgt_vocab_size=len(data_manager.tgt_vocab),
        d_model=config.get('model.d_model', 512),
        d_ff=config.get('model.d_ff', 2048),
        n_heads=config.get('model.n_heads', 8),
        n_layers=config.get('model.n_layers', 6),
        max_len=config.get('data.max_seq_len', 5000),
        pos_encoding=config.get('model.pos_encoding', 'sinusoidal'),
        dropout=config.get('model.dropout', 0.1),
        share_embeddings=config.get('model.share_embeddings', True)
    )
    
    print("\nLoading checkpoint...")
    checkpoint_path = args.checkpoint or os.path.join(
        config.get('logging.checkpoint_dir', 'checkpoints'),
        f'best_model_{config.get("model.pos_encoding", "sinusoidal")}.pt'
    )
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    translator = Translator(
        model=model,
        src_vocab=data_manager.src_vocab,
        tgt_vocab=data_manager.tgt_vocab,
        device=device
    )
    
    if args.sentence:
        print(f"\nSource (Chinese): {args.sentence}")
        result = translator.translate(
            args.sentence,
            max_len=config.get('data.max_seq_len', 128),
            beam_size=args.beam_size,
            return_attn=args.return_attention
        )
        print(f"Translation (English): {result['translation']}")
        
        if args.return_attention and 'attn_weights' in result:
            print("\nAttention weights available for analysis.")
            
    else:
        print("\nEnter Chinese sentences to translate (type 'quit' to exit):")
        while True:
            try:
                sentence = input("\nChinese: ").strip()
                if sentence.lower() in ['quit', 'exit', 'q']:
                    break
                if not sentence:
                    continue
                    
                result = translator.translate(
                    sentence,
                    max_len=config.get('data.max_seq_len', 128),
                    beam_size=args.beam_size
                )
                print(f"English: {result['translation']}")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Transformer-based Machine Translation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Train a model with standard training
  python main.py train --config config/config.yaml
  
  # Train with curriculum learning and syntax bias
  python main.py train_curriculum --config config/config.yaml --use-syntax-bias
  
  # Train with style adapter
  python main.py train_style --config config/config.yaml --use-style-adapter
  
  # Train with RL fine-tuning
  python main.py train_rl --config config/config.yaml --checkpoint checkpoints/best_model.pt
  
  # Translate with style control
  python main.py translate_style --config config/config.yaml --sentence "我喜欢机器学习" --style formal
  
  # Compare different styles
  python main.py compare_styles --config config/config.yaml --max-samples 50
  
  # Evaluate a trained model
  python main.py evaluate --config config/config.yaml --checkpoint checkpoints/best_model_rotary.pt
  
  # Compare different positional encodings
  python main.py compare --config config/config.yaml
  
  # Interactive translation mode
  python main.py translate --config config/config.yaml
        '''
    )
    
    parser.add_argument(
        'mode',
        choices=['train', 'train_curriculum', 'train_style', 'train_rl', 
                 'evaluate', 'compare', 'compare_styles', 'translate', 'translate_style'],
        help='Operation mode: train, train_curriculum, train_style, train_rl, evaluate, compare, compare_styles, translate, or translate_style'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file (default: config/config.yaml)'
    )
    
    parser.add_argument(
        '--pos-encoding',
        choices=['sinusoidal', 'learnable', 'rotary', 'flipped', 'rotary_flipped'],
        help='Positional encoding type (overrides config)'
    )
    
    parser.add_argument(
        '--use-syntax-bias',
        action='store_true',
        help='Enable syntax tree structure bias in attention'
    )
    
    parser.add_argument(
        '--use-style-adapter',
        action='store_true',
        help='Enable style adapter module'
    )
    
    parser.add_argument(
        '--style',
        choices=['formal', 'informal', 'technical', 'creative', 'neutral', 
                 'simple', 'detailed', 'poetic', 'business', 'casual'],
        help='Translation style for translate_style and train_rl modes'
    )
    
    parser.add_argument(
        '--max-samples',
        type=int,
        default=100,
        help='Maximum number of samples for comparison (default: 100)'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        help='Path to model checkpoint file'
    )
    
    parser.add_argument(
        '--sentence', '-s',
        type=str,
        help='Chinese sentence to translate (for translate mode)'
    )
    
    parser.add_argument(
        '--beam-size',
        type=int,
        default=1,
        help='Beam size for beam search (default: 1, greedy search)'
    )
    
    parser.add_argument(
        '--long-sentence-threshold',
        type=int,
        default=50,
        help='Threshold for long sentence evaluation (default: 50 tokens)'
    )
    
    parser.add_argument(
        '--return-attention',
        action='store_true',
        help='Return attention weights during translation'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("Transformer-based Machine Translation System v3.0")
    print("=" * 60)
    
    print(f"\nMode: {args.mode}")
    print(f"Config: {args.config}")
    
    config = ConfigManager(args.config)
    
    if args.pos_encoding:
        config.update('model.pos_encoding', args.pos_encoding)
        print(f"Positional encoding: {args.pos_encoding}")
        
    if args.use_syntax_bias:
        config.update('model.use_syntax_bias', True)
        print(f"Syntax Tree Bias: Enabled")
        
    if args.use_style_adapter:
        config.update('style_adapter.enabled', True)
        print(f"Style Adapter: Enabled")
        
    if args.style:
        print(f"Style: {args.style}")
        
    if args.mode == 'train':
        train_model(args, config)
        
    elif args.mode == 'train_curriculum':
        train_with_curriculum(args, config)
        
    elif args.mode == 'train_style':
        train_with_style_adapter(args, config)
        
    elif args.mode == 'train_rl':
        train_with_rl(args, config)
        
    elif args.mode == 'evaluate':
        evaluate_model(args, config)
        
    elif args.mode == 'compare':
        compare_positional_encodings(args, config)
        
    elif args.mode == 'compare_styles':
        compare_styles(args, config)
        
    elif args.mode == 'translate':
        translate_sentence(args, config)
        
    elif args.mode == 'translate_style':
        translate_with_style(args, config)
        
    else:
        print(f"Unknown mode: {args.mode}")
        parser.print_help()


if __name__ == '__main__':
    main()
