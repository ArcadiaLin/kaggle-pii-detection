#!/usr/bin/env python3
"""
PII Detection - Ensemble Inference and Evaluation Script

Based on the 1st place solution approach:
1. Load multiple trained models (Multi-Dropout, BiLSTM, Distillation, exp073, exp076)
2. Generate predictions on validation data
3. Use Optuna to find optimal weights and thresholds
4. Apply postprocessing rules
5. Calculate final F-beta score

Usage:
    # Sequential inference (default)
    python ensemble_inference.py --mode eval --n_trials 30 --batch_size 32

    # Parallel inference across 4 GPUs (faster!)
    python ensemble_inference.py --mode eval --n_trials 30 --batch_size 32 --parallel --num_gpus 4

    # Generate predictions on test data
    python ensemble_inference.py --mode predict --parallel --num_gpus 4
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from tqdm.auto import tqdm
from functools import partial
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoConfig
from datasets import Dataset
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Import custom modules
import sys
sys.path.insert(0, str(Path(__file__).parent))
from src.model_multi_dropouts import CustomModel as MultiDropoutModel
from src.model_bilstm import CustomModel as BiLSTMModel
from src.piidd_postprocessing import label_postprocessing, filter_student_preds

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
NUM_LABELS = len(LABEL2ID)

# Model configurations
MODEL_GROUPS = {
    'multidropout': {
        'paths': [f'models/multidropouts-{i}-lr8e-05' for i in range(4)],
        'model_type': 'multidropout',
        'folds': [0, 1, 2, 3]
    },
    'bilstm': {
        'paths': [f'models/bilstm-fold{i}-seed42-maxlen2048' for i in range(4)],
        'model_type': 'bilstm',
        'folds': [0, 1, 2, 3]
    },
    'distil': {
        'paths': [f'models/distil-fold{i}' for i in range(4)],
        'model_type': 'standard',
        'folds': [0, 1, 2, 3]
    },
    'exp073': {
        'paths': ['models/exp073_train_42_0/checkpoint-778'],
        'model_type': 'standard',
        'folds': [0]
    },
    'exp076': {
        'paths': ['models/exp076_train_42_0/checkpoint-1164'],
        'model_type': 'standard',
        'folds': [0]
    }
}

# ============================================================================
# Metrics
# ============================================================================

class PRFScore:
    """Precision / Recall / F-beta score calculator"""
    
    def __init__(self, tp=0, fp=0, fn=0):
        self.tp = tp
        self.fp = fp
        self.fn = fn
    
    def __iadd__(self, other):
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        return self
    
    @property
    def precision(self):
        return self.tp / (self.tp + self.fp + 1e-10)
    
    @property
    def recall(self):
        return self.tp / (self.tp + self.fn + 1e-10)
    
    def fbeta(self, beta=5):
        p, r = self.precision, self.recall
        return (1 + beta**2) * p * r / (beta**2 * p + r + 1e-10)


def compute_fbeta(pred_df: pd.DataFrame, gt_df: pd.DataFrame, beta: float = 5) -> Dict:
    """Compute F-beta score"""
    references = {(row.document, row.token, row.label) for row in gt_df.itertuples()}
    predictions = {(row.document, row.token, row.label) for row in pred_df.itertuples()}
    
    score_per_type = defaultdict(PRFScore)
    references = set(references)
    
    for ex in predictions:
        pred_type = ex[-1]
        if pred_type != 'O':
            pred_type = pred_type[2:]
        
        if ex in references:
            score_per_type[pred_type].tp += 1
            references.remove(ex)
        else:
            score_per_type[pred_type].fp += 1
    
    for doc, tok, ref_type in references:
        if ref_type != 'O':
            ref_type = ref_type[2:]
        score_per_type[ref_type].fn += 1
    
    totals = PRFScore()
    for prf in score_per_type.values():
        totals += prf
    
    return {
        'precision': totals.precision,
        'recall': totals.recall,
        'fbeta': totals.fbeta(beta),
        'per_type': {k: {'p': v.precision, 'r': v.recall, 'f5': v.fbeta(5)} 
                     for k, v in score_per_type.items() if k != 'O'}
    }

# ============================================================================
# Data Loading
# ============================================================================

def tokenize(example, tokenizer, max_length):
    """Tokenize a single example"""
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
    
    return {
        **tokenized,
        "token_map": token_map,
    }


def load_data(data_path: str, fold: int = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and prepare data"""
    with open(data_path) as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    df['fold'] = df['document'] % 4
    
    if fold is not None:
        valid_df = df[df['fold'] == fold].reset_index(drop=True)
        train_df = df[df['fold'] != fold].reset_index(drop=True)
    else:
        valid_df = df
        train_df = df
    
    return train_df, valid_df


def get_reference_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create reference dataframe for evaluation"""
    ref_df = df[['document', 'tokens', 'labels']].copy()
    ref_df = ref_df.explode(['tokens', 'labels']).reset_index(drop=True)
    ref_df = ref_df.rename(columns={'tokens': 'token_str', 'labels': 'label'})
    ref_df['token'] = ref_df.groupby('document').cumcount()
    
    reference_df = ref_df[ref_df['label'] != 'O'].copy()
    reference_df = reference_df.reset_index().rename(columns={'index': 'row_id'})
    return reference_df[['row_id', 'document', 'token', 'label', 'token_str']]

# ============================================================================
# Model Loading
# ============================================================================

def load_model(model_path: str, model_type: str, device: str = 'cuda'):
    """Load a trained model"""
    config = AutoConfig.from_pretrained(model_path)
    config.num_labels = NUM_LABELS
    
    if model_type == 'multidropout':
        model = MultiDropoutModel.from_pretrained(model_path, config=config)
    elif model_type == 'bilstm':
        model = BiLSTMModel.from_pretrained(model_path, config=config)
    else:  # standard
        model = AutoModelForTokenClassification.from_pretrained(model_path, config=config)
    
    model.to(device)
    model.eval()
    return model


def get_available_models() -> Dict:
    """Get available trained models"""
    available = {}
    for group_name, group_config in MODEL_GROUPS.items():
        available_paths = []
        available_folds = []
        for path, fold in zip(group_config['paths'], group_config['folds']):
            if Path(path).exists() and (Path(path) / 'model.safetensors').exists():
                available_paths.append(path)
                available_folds.append(fold)
            elif Path(path).exists() and (Path(path) / 'pytorch_model.bin').exists():
                available_paths.append(path)
                available_folds.append(fold)
        
        if available_paths:
            available[group_name] = {
                'paths': available_paths,
                'model_type': group_config['model_type'],
                'folds': available_folds
            }
    return available

# ============================================================================
# Inference
# ============================================================================

@torch.no_grad()
def predict_batch(model, batch, device):
    """Run inference on a batch"""
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    probs = F.softmax(logits, dim=-1)
    
    return probs.cpu().numpy()


def run_inference(model, dataset, tokenizer, max_length=2048, batch_size=4, device='cuda', use_multiproc=True):
    """Run inference on dataset"""
    # Tokenize dataset
    ds = Dataset.from_dict({
        "tokens": dataset.tokens.tolist(),
        "trailing_whitespace": dataset.trailing_whitespace.tolist(),
        "document": dataset.document.tolist(),
    })

    # Note: num_proc=4 causes zombie processes when used with ThreadPoolExecutor
    # Disable multiprocessing when running in parallel mode (use_multiproc=False)
    ds = ds.map(
        lambda x: tokenize(x, tokenizer, max_length),
        remove_columns=['tokens', 'trailing_whitespace'],
        num_proc=4 if use_multiproc else None
    )

    # Store token_maps and offsets before setting format
    all_token_maps = [ds[i]['token_map'] for i in range(len(ds))]
    all_offsets = [ds[i]['offset_mapping'] for i in range(len(ds))]

    ds.set_format('torch', columns=['input_ids', 'attention_mask'])

    dataloader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_probs = []

    for batch in tqdm(dataloader, desc="Inference"):
        probs = predict_batch(model, batch, device)
        all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)

    return all_probs, all_token_maps, all_offsets


def probs_to_predictions(probs, token_maps, offsets, documents, tokens_list, threshold=0.9):
    """Convert probabilities to prediction dataframe"""
    preds = probs.argmax(-1)
    preds_without_O = probs[:, :, :12].argmax(-1)
    O_preds = probs[:, :, 12]
    preds_final = np.where(O_preds < threshold, preds_without_O, preds)
    
    results = []
    for idx, (p, token_map, offset, doc, tokens) in enumerate(
        zip(preds_final, token_maps, offsets, documents, tokens_list)
    ):
        seen_pairs = set()
        for token_pred, (start_idx, end_idx) in zip(p, offset):
            label_pred = ID2LABEL[token_pred]
            
            if start_idx + end_idx == 0:
                continue
            
            if start_idx >= len(token_map):
                continue
                
            if token_map[start_idx] == -1:
                start_idx += 1
                if start_idx >= len(token_map):
                    continue
            
            while start_idx < len(token_map) and token_map[start_idx] < len(tokens) and tokens[token_map[start_idx]].isspace():
                start_idx += 1
            
            if start_idx >= len(token_map):
                continue
            
            original_token_id = token_map[start_idx]
            if original_token_id >= len(tokens):
                continue
            
            if label_pred != "O":
                pair = (doc, original_token_id)
                if pair not in seen_pairs:
                    results.append({
                        'document': doc,
                        'token': original_token_id,
                        'label': label_pred,
                        'token_str': tokens[original_token_id]
                    })
                    seen_pairs.add(pair)
    
    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.drop_duplicates(['document', 'token']).reset_index(drop=True)
        df['row_id'] = list(range(len(df)))
    return df

# ============================================================================
# Ensemble
# ============================================================================

def ensemble_probs(all_probs: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """Weighted average of probabilities"""
    weights = np.array(weights) / sum(weights)
    result = np.zeros_like(all_probs[0])
    for prob, w in zip(all_probs, weights):
        result += prob * w
    return result


def run_inference_on_gpu(model, valid_df, tokenizer, max_length, batch_size, device, group_name):
    """Run inference for a single model on a specific GPU"""
    print(f"  [{device}] Running inference for {group_name}...")

    try:
        probs, maps, offs = run_inference(
            model, valid_df, tokenizer,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            use_multiproc=False  # Disable multiprocessing in threaded context
        )

        print(f"  [{device}] Finished {group_name}")
        return group_name, probs, maps, offs

    except Exception as e:
        print(f"  [{device}] Error inference {group_name}: {e}")
        import traceback
        traceback.print_exc()
        return group_name, None, None, None


def run_parallel_inference(model_infos, valid_df, tokenizer, max_length, batch_size, num_gpus=4):
    """Run inference on multiple models in parallel across GPUs

    Strategy: Load models serially (to avoid conflicts), then run inference in parallel
    """
    results = {}
    token_maps = None
    offsets = None

    # Load all models first (serially to avoid conflicts)
    print(f"  Loading {len(model_infos)} models across {num_gpus} GPUs...")
    loaded_models = []
    for i, (group_name, model_path, model_type) in enumerate(model_infos):
        gpu_id = i % num_gpus
        device = f'cuda:{gpu_id}'
        print(f"    Loading {group_name} to {device}...")
        try:
            model = load_model(model_path, model_type, device)
            loaded_models.append((group_name, model, device))
        except Exception as e:
            print(f"    Error loading {group_name}: {e}")

    # Run inference in parallel
    print(f"  Running inference in parallel...")
    with ThreadPoolExecutor(max_workers=len(loaded_models)) as executor:
        futures = {}

        for group_name, model, device in loaded_models:
            future = executor.submit(
                run_inference_on_gpu,
                model, valid_df, tokenizer, max_length, batch_size, device, group_name
            )
            futures[future] = group_name

        for future in as_completed(futures):
            group_name, probs, maps, offs = future.result()
            if probs is not None:
                results[group_name] = probs
                if token_maps is None:
                    token_maps = maps
                    offsets = offs

    # Clean up all models
    for group_name, model, device in loaded_models:
        del model
    torch.cuda.empty_cache()

    return results, token_maps, offsets


def voting_ensemble(all_preds: List[pd.DataFrame], threshold: int = 1) -> pd.DataFrame:
    """Voting ensemble - keep predictions that appear >= threshold times"""
    if len(all_preds) == 0:
        return pd.DataFrame(columns=['document', 'token', 'label', 'token_str'])
    
    # Count votes for each (document, token, label)
    votes = defaultdict(int)
    token_strs = {}
    
    for pred_df in all_preds:
        for _, row in pred_df.iterrows():
            key = (row['document'], row['token'], row['label'])
            votes[key] += 1
            token_strs[key] = row['token_str']
    
    # Keep predictions with enough votes
    results = []
    for key, count in votes.items():
        if count >= threshold:
            doc, tok, label = key
            results.append({
                'document': doc,
                'token': tok,
                'label': label,
                'token_str': token_strs[key]
            })
    
    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.drop_duplicates(['document', 'token']).reset_index(drop=True)
        df['row_id'] = list(range(len(df)))
    return df

# ============================================================================
# Optuna Optimization
# ============================================================================

def optimize_ensemble(all_probs_dict: Dict, valid_df: pd.DataFrame, reference_df: pd.DataFrame,
                      token_maps: List, offsets: List, n_trials: int = 100):
    """Use Optuna to find optimal weights and thresholds"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    documents = valid_df.document.tolist()
    tokens_list = valid_df.tokens.tolist()

    # Prepare doc2tokens for postprocessing
    doc2tokens = {str(row['document']): row['tokens'] for _, row in valid_df.iterrows()}
    data_for_postproc = valid_df.to_dict('records')

    def objective(trial):
        # Sample weights for each model group
        weights = {}
        for group_name in all_probs_dict.keys():
            weights[group_name] = trial.suggest_float(f'w_{group_name}', 0.0, 1.0)

        # O-class threshold (for high recall)
        o_threshold = trial.suggest_float('o_threshold', 0.7, 0.99)

        # Combine probabilities
        all_probs = []
        all_weights = []
        for group_name, probs in all_probs_dict.items():
            all_probs.append(probs)
            all_weights.append(weights[group_name])

        if sum(all_weights) == 0:
            return 0.0

        combined_probs = ensemble_probs(all_probs, all_weights)

        # Convert to predictions with optimized threshold
        pred_df = probs_to_predictions(
            combined_probs, token_maps, offsets, documents, tokens_list,
            threshold=o_threshold
        )

        if len(pred_df) == 0:
            return 0.0

        # Apply postprocessing
        try:
            pred_df = label_postprocessing(pred_df.copy(), doc2tokens, data_for_postproc)
        except Exception as e:
            pass

        # Calculate F-beta
        metrics = compute_fbeta(pred_df, reference_df, beta=5)
        return metrics['fbeta']

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest F-beta: {study.best_value:.5f}")
    print("Best parameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v:.4f}")

    return study.best_params, study.best_value


def apply_optimized_ensemble(all_probs_dict: Dict, best_params: Dict,
                             valid_df: pd.DataFrame, reference_df: pd.DataFrame,
                             token_maps: List, offsets: List) -> Tuple[pd.DataFrame, Dict]:
    """Apply optimized weights and threshold to generate final predictions"""
    documents = valid_df.document.tolist()
    tokens_list = valid_df.tokens.tolist()

    # Prepare doc2tokens for postprocessing
    doc2tokens = {str(row['document']): row['tokens'] for _, row in valid_df.iterrows()}
    data_for_postproc = valid_df.to_dict('records')

    # Extract weights from best_params
    weights = []
    for group_name in all_probs_dict.keys():
        w = best_params.get(f'w_{group_name}', 1.0)
        weights.append(w)

    o_threshold = best_params.get('o_threshold', 0.9)

    # Combine probabilities with optimized weights
    all_probs = list(all_probs_dict.values())
    combined_probs = ensemble_probs(all_probs, weights)

    # Convert to predictions
    pred_df = probs_to_predictions(
        combined_probs, token_maps, offsets, documents, tokens_list,
        threshold=o_threshold
    )

    # Apply postprocessing
    if len(pred_df) > 0:
        try:
            pred_df = label_postprocessing(pred_df.copy(), doc2tokens, data_for_postproc)
        except Exception as e:
            print(f"Postprocessing warning: {e}")

    # Calculate metrics
    if len(pred_df) > 0:
        metrics = compute_fbeta(pred_df, reference_df, beta=5)
    else:
        metrics = {'precision': 0, 'recall': 0, 'fbeta': 0, 'per_type': {}}

    return pred_df, metrics

# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='PII Detection Ensemble Inference')
    parser.add_argument('--mode', type=str, default='eval', choices=['eval', 'predict'],
                        help='Mode: eval (evaluate on validation) or predict (generate predictions)')
    parser.add_argument('--data_path', type=str, default='data/processed/train_with_folds.json',
                        help='Path to data file')
    parser.add_argument('--max_length', type=int, default=2048, help='Max sequence length')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--n_trials', type=int, default=100, help='Number of Optuna trials')
    parser.add_argument('--num_gpus', type=int, default=4, help='Number of GPUs for parallel inference')
    parser.add_argument('--parallel', action='store_true', help='Enable parallel inference across GPUs')
    parser.add_argument('--sample_size', type=int, default=0, help='Random sample size for quick testing (0=use all)')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--output', type=str, default='ensemble_results.json', help='Output file')
    args = parser.parse_args()
    
    print("="*80)
    print("PII Detection - Ensemble Inference")
    print("="*80)
    
    # Check available models
    available_models = get_available_models()
    print(f"\nAvailable model groups: {list(available_models.keys())}")
    for group_name, config in available_models.items():
        print(f"  {group_name}: {len(config['paths'])} models (folds: {config['folds']})")
    
    if len(available_models) == 0:
        print("ERROR: No trained models found!")
        return
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-large')
    
    # Run OOF evaluation for each fold
    all_fold_results = {}
    all_probs_by_fold = defaultdict(dict)
    
    for fold in range(4):
        print(f"\n{'='*40}")
        print(f"Processing Fold {fold}")
        print(f"{'='*40}")

        # Load validation data for this fold
        _, valid_df = load_data(args.data_path, fold=fold)

        # Random sampling for quick testing
        if args.sample_size > 0 and len(valid_df) > args.sample_size:
            valid_df = valid_df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)
            print(f"Sampled {args.sample_size} samples for quick testing")

        reference_df = get_reference_df(valid_df)
        
        print(f"Validation samples: {len(valid_df)}")
        print(f"Reference PII labels: {len(reference_df)}")
        
        # Get predictions from each model group
        fold_probs = {}
        token_maps = None
        offsets = None

        # Build list of models to run for this fold
        model_infos = []
        for group_name, config in available_models.items():
            # Find model for this fold
            if fold in config['folds']:
                idx = config['folds'].index(fold)
                model_path = config['paths'][idx]
            elif len(config['paths']) > 0:
                # Use first available model if fold-specific not available
                model_path = config['paths'][0]
            else:
                continue
            model_infos.append((group_name, model_path, config['model_type']))

        if args.parallel and len(model_infos) > 1:
            # Parallel inference across GPUs
            print(f"\n  Running parallel inference on {args.num_gpus} GPUs for {len(model_infos)} models...")
            fold_probs, token_maps, offsets = run_parallel_inference(
                model_infos, valid_df, tokenizer,
                max_length=args.max_length,
                batch_size=args.batch_size,
                num_gpus=args.num_gpus
            )
        else:
            # Sequential inference (original behavior)
            for group_name, model_path, model_type in model_infos:
                print(f"\n  Loading {group_name} from {model_path}...")

                try:
                    model = load_model(model_path, model_type, args.device)
                    probs, maps, offs = run_inference(
                        model, valid_df, tokenizer,
                        max_length=args.max_length,
                        batch_size=args.batch_size,
                        device=args.device
                    )

                    fold_probs[group_name] = probs
                    if token_maps is None:
                        token_maps = maps
                        offsets = offs

                    # Clean up
                    del model
                    torch.cuda.empty_cache()

                except Exception as e:
                    print(f"    Error loading {group_name}: {e}")
                    continue
        
        all_probs_by_fold[fold] = fold_probs
        
        if len(fold_probs) == 0:
            print(f"  No models available for fold {fold}, skipping...")
            continue
        
        # Quick evaluation with equal weights
        print(f"\n  Quick evaluation (equal weights)...")
        equal_probs = ensemble_probs(
            list(fold_probs.values()), 
            [1.0] * len(fold_probs)
        )
        
        pred_df = probs_to_predictions(
            equal_probs, token_maps, offsets,
            valid_df.document.tolist(), valid_df.tokens.tolist(),
            threshold=0.9
        )
        
        metrics = compute_fbeta(pred_df, reference_df, beta=5)
        print(f"  F-beta (equal weights, no postproc): {metrics['fbeta']:.5f}")
        
        all_fold_results[fold] = {
            'n_samples': len(valid_df),
            'n_pii': len(reference_df),
            'fbeta_equal': metrics['fbeta'],
            'models_used': list(fold_probs.keys())
        }
    
    # Optuna optimization on all folds combined (if in eval mode)
    if args.mode == 'eval' and len(all_fold_results) > 0:
        print(f"\n{'='*80}")
        print("Running Optuna optimization...")
        print(f"{'='*80}")

        # Use fold 0 for optimization (or combine later)
        if 0 in all_probs_by_fold and len(all_probs_by_fold[0]) > 0:
            _, valid_df = load_data(args.data_path, fold=0)
            reference_df = get_reference_df(valid_df)

            # Get token_maps and offsets
            first_group = list(available_models.keys())[0]
            model_path = available_models[first_group]['paths'][0]
            model = load_model(model_path, available_models[first_group]['model_type'], args.device)
            _, token_maps, offsets = run_inference(
                model, valid_df, tokenizer,
                max_length=args.max_length,
                batch_size=args.batch_size,
                device=args.device
            )
            del model
            torch.cuda.empty_cache()

            best_params, best_fbeta = optimize_ensemble(
                all_probs_by_fold[0], valid_df, reference_df,
                token_maps, offsets, n_trials=args.n_trials
            )

            # Apply optimized weights and evaluate
            print(f"\n{'='*80}")
            print("Applying optimized weights...")
            print(f"{'='*80}")

            pred_df, final_metrics = apply_optimized_ensemble(
                all_probs_by_fold[0], best_params, valid_df, reference_df,
                token_maps, offsets
            )

            print(f"\nFinal Results with Optimized Weights:")
            print(f"  Precision: {final_metrics['precision']:.5f}")
            print(f"  Recall:    {final_metrics['recall']:.5f}")
            print(f"  F-beta:    {final_metrics['fbeta']:.5f}")

            if 'per_type' in final_metrics:
                print(f"\nPer-type metrics:")
                for pii_type, type_metrics in sorted(final_metrics['per_type'].items()):
                    print(f"  {pii_type:20s}: P={type_metrics['p']:.3f}, R={type_metrics['r']:.3f}, F5={type_metrics['f5']:.3f}")

            all_fold_results['optuna'] = {
                'best_fbeta': best_fbeta,
                'final_fbeta': final_metrics['fbeta'],
                'precision': final_metrics['precision'],
                'recall': final_metrics['recall'],
                'best_params': best_params,
                'per_type': final_metrics.get('per_type', {})
            }

            # Save predictions
            if len(pred_df) > 0:
                pred_output = args.output.replace('.json', '_predictions.csv')
                pred_df.to_csv(pred_output, index=False)
                print(f"\nPredictions saved to {pred_output}")
    
    # Save results
    print(f"\n{'='*80}")
    print("Results Summary")
    print(f"{'='*80}")
    
    for fold, results in all_fold_results.items():
        if fold == 'optuna':
            print(f"\nOptuna Best F-beta: {results['best_fbeta']:.5f}")
        else:
            print(f"\nFold {fold}:")
            print(f"  Samples: {results['n_samples']}")
            print(f"  PII labels: {results['n_pii']}")
            print(f"  F-beta (equal weights): {results['fbeta_equal']:.5f}")
            print(f"  Models: {results['models_used']}")
    
    # Save to file
    with open(args.output, 'w') as f:
        json.dump(all_fold_results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
