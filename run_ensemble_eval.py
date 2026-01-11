#!/usr/bin/env python3
"""
PII Detection - Simplified Ensemble Evaluation Script

This script:
1. Loads all available trained models
2. Runs OOF (Out-of-Fold) predictions
3. Evaluates using weighted voting ensemble
4. Optionally runs Optuna to optimize weights

Usage:
    python run_ensemble_eval.py                    # Quick eval with equal weights
    python run_ensemble_eval.py --optuna           # Run Optuna optimization
    python run_ensemble_eval.py --fold 0           # Eval only fold 0
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoConfig
from datasets import Dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================================
# Configuration
# ============================================================================

LABEL2ID = {
    'B-EMAIL': 0, 'B-ID_NUM': 1, 'B-NAME_STUDENT': 2,
    'B-PHONE_NUM': 3, 'B-STREET_ADDRESS': 4, 'B-URL_PERSONAL': 5,
    'B-USERNAME': 6, 'I-ID_NUM': 7, 'I-NAME_STUDENT': 8,
    'I-PHONE_NUM': 9, 'I-STREET_ADDRESS': 10, 'I-URL_PERSONAL': 11,
    'O': 12
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ============================================================================
# Metrics (F-beta)
# ============================================================================

def compute_fbeta(pred_df: pd.DataFrame, gt_df: pd.DataFrame, beta: float = 5) -> Dict:
    """Compute micro F-beta score"""
    if len(pred_df) == 0:
        return {'precision': 0, 'recall': 0, 'fbeta': 0}
    
    references = {(row.document, row.token, row.label) for row in gt_df.itertuples()}
    predictions = {(row.document, row.token, row.label) for row in pred_df.itertuples()}
    
    tp = len(predictions & references)
    fp = len(predictions - references)
    fn = len(references - predictions)
    
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    fbeta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-10)
    
    return {'precision': precision, 'recall': recall, 'fbeta': fbeta, 'tp': tp, 'fp': fp, 'fn': fn}

# ============================================================================
# Data Loading
# ============================================================================

def load_data(data_path: str = 'data/processed/train_with_folds.json'):
    """Load competition data"""
    with open(data_path) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df['fold'] = df['document'] % 4
    return df

def get_reference_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create reference DataFrame for evaluation"""
    records = []
    for _, row in df.iterrows():
        for i, (token, label) in enumerate(zip(row['tokens'], row['labels'])):
            if label != 'O':
                records.append({
                    'document': row['document'],
                    'token': i,
                    'label': label,
                    'token_str': token
                })
    return pd.DataFrame(records)

# ============================================================================
# Model Loading & Inference
# ============================================================================

def find_available_models():
    """Find all available trained models"""
    models_dir = Path('models')
    available = []

    model_patterns = [
        ('multidropouts-{}-lr8e-05', 'multidropout', [0, 1, 2, 3]),
        ('bilstm-fold{}-seed42-maxlen2048', 'bilstm', [0, 1, 2, 3]),
        ('distil-fold{}', 'standard', [0, 1, 2, 3]),
        ('exp073_train_42_0', 'standard', [0]),
        ('exp076_train_42_0', 'standard', [0]),
    ]

    for pattern, model_type, folds in model_patterns:
        for fold in folds:
            if '{}' in pattern:
                model_name = pattern.format(fold)
            else:
                model_name = pattern

            model_path = models_dir / model_name

            # Check for model file in main directory
            has_model = (model_path / 'model.safetensors').exists() or \
                        (model_path / 'pytorch_model.bin').exists()

            # If not found, check in checkpoint directories
            actual_path = model_path
            if not has_model and model_path.exists():
                checkpoints = sorted(model_path.glob('checkpoint-*'),
                                    key=lambda x: int(x.name.split('-')[1]) if x.name.split('-')[1].isdigit() else 0,
                                    reverse=True)
                for ckpt in checkpoints:
                    if (ckpt / 'model.safetensors').exists() or (ckpt / 'pytorch_model.bin').exists():
                        has_model = True
                        actual_path = ckpt
                        break

            if has_model:
                available.append({
                    'name': model_name,
                    'path': str(actual_path),
                    'type': model_type,
                    'fold': fold
                })

                # exp073/076 only have fold 0, but can be used for all folds
                if pattern in ['exp073_train_42_0', 'exp076_train_42_0']:
                    break

    return available

def load_model(model_path: str, device: str = 'cuda'):
    """Load a trained model"""
    try:
        # Try loading as standard model first
        model = AutoModelForTokenClassification.from_pretrained(
            model_path,
            ignore_mismatched_sizes=True
        )
        model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"  Warning: Could not load {model_path}: {e}")
        return None

def tokenize_data(df: pd.DataFrame, tokenizer, max_length: int = 2048):
    """Tokenize dataframe"""
    def tokenize_example(example):
        text = []
        token_map = []
        idx = 0
        
        for t, ws in zip(example["tokens"], example["trailing_whitespace"]):
            text.append(t)
            token_map.extend([idx] * len(t))
            if ws:
                text.append(" ")
                token_map.append(-1)
            idx += 1
        
        tokenized = tokenizer(
            "".join(text),
            return_offsets_mapping=True,
            max_length=max_length,
            truncation=True,
            padding='max_length'
        )
        
        return {**tokenized, "token_map": token_map}
    
    ds = Dataset.from_dict({
        "tokens": df.tokens.tolist(),
        "trailing_whitespace": df.trailing_whitespace.tolist(),
        "document": df.document.tolist(),
    })
    
    ds = ds.map(tokenize_example, remove_columns=['tokens', 'trailing_whitespace'], num_proc=4)
    return ds

@torch.no_grad()
def run_inference(model, dataset, batch_size: int = 4, device: str = 'cuda'):
    """Run inference and return probabilities"""
    dataset.set_format('torch', columns=['input_ids', 'attention_mask'])
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_probs = []
    for batch in tqdm(dataloader, desc="  Inference", leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(outputs.logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
    
    return np.concatenate(all_probs, axis=0)

def probs_to_predictions(probs, dataset, df, threshold: float = 0.9):
    """Convert probabilities to prediction dataframe"""
    preds = probs.argmax(-1)
    preds_without_O = probs[:, :, :12].argmax(-1)
    O_preds = probs[:, :, 12]
    preds_final = np.where(O_preds < threshold, preds_without_O, preds)
    
    results = []
    for idx in range(len(dataset)):
        doc = dataset[idx]['document']
        tokens = df.iloc[idx]['tokens']
        token_map = dataset[idx]['token_map']
        offsets = dataset[idx]['offset_mapping']
        
        seen = set()
        for token_pred, (start, end) in zip(preds_final[idx], offsets):
            if start + end == 0 or start >= len(token_map):
                continue
            
            if token_map[start] == -1:
                start += 1
                if start >= len(token_map):
                    continue
            
            orig_idx = token_map[start]
            if orig_idx >= len(tokens):
                continue
            
            label = ID2LABEL[token_pred]
            if label != 'O' and (doc, orig_idx) not in seen:
                results.append({
                    'document': doc,
                    'token': orig_idx,
                    'label': label,
                    'token_str': tokens[orig_idx]
                })
                seen.add((doc, orig_idx))
    
    return pd.DataFrame(results) if results else pd.DataFrame(columns=['document', 'token', 'label', 'token_str'])

# ============================================================================
# Ensemble Methods
# ============================================================================

def weighted_average_probs(all_probs: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """Weighted average of probability arrays"""
    weights = np.array(weights) / sum(weights)
    result = np.zeros_like(all_probs[0])
    for prob, w in zip(all_probs, weights):
        result += prob * w
    return result

def voting_predictions(all_preds: List[pd.DataFrame], min_votes: int = 1) -> pd.DataFrame:
    """Voting ensemble of predictions"""
    votes = Counter()
    token_strs = {}
    
    for pred_df in all_preds:
        for _, row in pred_df.iterrows():
            key = (row['document'], row['token'], row['label'])
            votes[key] += 1
            token_strs[key] = row['token_str']
    
    results = []
    for key, count in votes.items():
        if count >= min_votes:
            doc, tok, label = key
            results.append({
                'document': doc,
                'token': tok,
                'label': label,
                'token_str': token_strs[key]
            })
    
    return pd.DataFrame(results) if results else pd.DataFrame(columns=['document', 'token', 'label', 'token_str'])

# ============================================================================
# Optuna Optimization
# ============================================================================

def run_optuna_optimization(all_probs: Dict[str, np.ndarray], dataset, df, reference_df, n_trials: int = 50):
    """Optimize ensemble weights using Optuna"""
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("Optuna not installed. Run: pip install optuna")
        return None, None
    
    model_names = list(all_probs.keys())
    
    def objective(trial):
        weights = [trial.suggest_float(f'w_{name}', 0.0, 1.0) for name in model_names]
        threshold = trial.suggest_float('threshold', 0.5, 0.99)
        
        if sum(weights) == 0:
            return 0.0
        
        combined = weighted_average_probs(list(all_probs.values()), weights)
        pred_df = probs_to_predictions(combined, dataset, df, threshold=threshold)
        metrics = compute_fbeta(pred_df, reference_df)
        return metrics['fbeta']
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    return study.best_params, study.best_value

# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=None, help='Specific fold to evaluate (default: all)')
    parser.add_argument('--optuna', action='store_true', help='Run Optuna optimization')
    parser.add_argument('--n_trials', type=int, default=50, help='Number of Optuna trials')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--threshold', type=float, default=0.9, help='O-label threshold')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("="*70)
    print("PII Detection - Ensemble Evaluation")
    print("="*70)
    
    # Find available models
    available_models = find_available_models()
    print(f"\nFound {len(available_models)} trained models:")
    for m in available_models:
        print(f"  - {m['name']} (fold {m['fold']}, type: {m['type']})")
    
    if not available_models:
        print("ERROR: No trained models found!")
        return
    
    # Load data
    print("\nLoading data...")
    df = load_data()
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-large')
    
    # Evaluate
    folds_to_eval = [args.fold] if args.fold is not None else range(4)
    all_results = {}
    
    for fold in folds_to_eval:
        print(f"\n{'='*70}")
        print(f"Evaluating Fold {fold}")
        print(f"{'='*70}")
        
        # Get validation data for this fold
        valid_df = df[df['fold'] == fold].reset_index(drop=True)
        reference_df = get_reference_df(valid_df)
        
        print(f"Validation samples: {len(valid_df)}")
        print(f"Reference PII tokens: {len(reference_df)}")
        
        # Tokenize
        print("Tokenizing...")
        dataset = tokenize_data(valid_df, tokenizer)
        
        # Get models for this fold
        fold_models = [m for m in available_models if m['fold'] == fold or m['name'].startswith('exp07')]
        
        if not fold_models:
            print(f"No models available for fold {fold}")
            continue
        
        # Run inference for each model
        all_probs = {}
        all_preds = []
        
        for model_info in fold_models:
            print(f"\nLoading {model_info['name']}...")
            model = load_model(model_info['path'], args.device)
            
            if model is None:
                continue
            
            probs = run_inference(model, dataset, args.batch_size, args.device)
            all_probs[model_info['name']] = probs
            
            # Individual predictions
            pred_df = probs_to_predictions(probs, dataset, valid_df, args.threshold)
            all_preds.append(pred_df)
            
            metrics = compute_fbeta(pred_df, reference_df)
            print(f"  Individual F5: {metrics['fbeta']:.5f} (P={metrics['precision']:.3f}, R={metrics['recall']:.3f})")
            
            # Clean up
            del model
            torch.cuda.empty_cache()
        
        if not all_probs:
            continue
        
        # Ensemble - Equal weights
        print(f"\n--- Ensemble Results (Fold {fold}) ---")
        
        combined_probs = weighted_average_probs(list(all_probs.values()), [1.0] * len(all_probs))
        ensemble_pred = probs_to_predictions(combined_probs, dataset, valid_df, args.threshold)
        ensemble_metrics = compute_fbeta(ensemble_pred, reference_df)
        print(f"Equal weights ensemble F5: {ensemble_metrics['fbeta']:.5f}")
        
        # Voting ensemble
        voting_pred = voting_predictions(all_preds, min_votes=max(1, len(all_preds)//2))
        voting_metrics = compute_fbeta(voting_pred, reference_df)
        print(f"Voting ensemble (≥{max(1, len(all_preds)//2)} votes) F5: {voting_metrics['fbeta']:.5f}")
        
        all_results[fold] = {
            'n_models': len(all_probs),
            'models': list(all_probs.keys()),
            'equal_weights_f5': ensemble_metrics['fbeta'],
            'voting_f5': voting_metrics['fbeta'],
        }
        
        # Optuna optimization
        if args.optuna:
            print(f"\nRunning Optuna optimization ({args.n_trials} trials)...")
            best_params, best_f5 = run_optuna_optimization(
                all_probs, dataset, valid_df, reference_df, args.n_trials
            )
            
            if best_params:
                print(f"\nOptuna Best F5: {best_f5:.5f}")
                print("Best weights:")
                for k, v in best_params.items():
                    print(f"  {k}: {v:.4f}")
                all_results[fold]['optuna_f5'] = best_f5
                all_results[fold]['optuna_params'] = best_params
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    for fold, results in all_results.items():
        print(f"\nFold {fold}:")
        print(f"  Models: {results['n_models']}")
        print(f"  Equal weights F5: {results['equal_weights_f5']:.5f}")
        print(f"  Voting F5: {results['voting_f5']:.5f}")
        if 'optuna_f5' in results:
            print(f"  Optuna F5: {results['optuna_f5']:.5f}")
    
    # Average across folds
    if len(all_results) > 1:
        avg_equal = np.mean([r['equal_weights_f5'] for r in all_results.values()])
        avg_voting = np.mean([r['voting_f5'] for r in all_results.values()])
        print(f"\nAverage across folds:")
        print(f"  Equal weights F5: {avg_equal:.5f}")
        print(f"  Voting F5: {avg_voting:.5f}")
    
    # Save results
    with open('ensemble_eval_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print("\nResults saved to ensemble_eval_results.json")


if __name__ == '__main__':
    main()
