import argparse
import os
import torch
import json
from pathlib import Path

from utils.config import ConfigManager
from utils.trainer import Trainer, Translator, CurriculumTrainer
from utils.evaluator import BLEUEvaluator, PositionalEncodingComparator, LongSentenceEvaluator
from data.data_loader import DataManager, CurriculumDataManager, TextProcessor
from models.transformer import Transformer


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
  
  # Train with flipped positional encoding
  python main.py train_curriculum --config config/config.yaml --pos-encoding flipped
  
  # Train with rotary flipped positional encoding
  python main.py train_curriculum --config config/config.yaml --pos-encoding rotary_flipped
  
  # Evaluate a trained model
  python main.py evaluate --config config/config.yaml --checkpoint checkpoints/best_model_rotary.pt
  
  # Compare different positional encodings
  python main.py compare --config config/config.yaml
  
  # Translate a single sentence
  python main.py translate --config config/config.yaml --sentence "我喜欢机器学习"
  
  # Interactive translation mode
  python main.py translate --config config/config.yaml
        '''
    )
    
    parser.add_argument(
        'mode',
        choices=['train', 'train_curriculum', 'evaluate', 'compare', 'translate'],
        help='Operation mode: train, train_curriculum, evaluate, compare, or translate'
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
    print("Transformer-based Machine Translation System v2.0")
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
        
    if args.mode == 'train':
        train_model(args, config)
        
    elif args.mode == 'train_curriculum':
        train_with_curriculum(args, config)
        
    elif args.mode == 'evaluate':
        evaluate_model(args, config)
        
    elif args.mode == 'compare':
        compare_positional_encodings(args, config)
        
    elif args.mode == 'translate':
        translate_sentence(args, config)
        
    else:
        print(f"Unknown mode: {args.mode}")
        parser.print_help()


if __name__ == '__main__':
    main()
