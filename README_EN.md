# Kaggle PII Data Detection

[Chinese](README.md) | [English]

## Project Overview and Approach
This project targets the Kaggle competition:
https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data

The modeling ideas and code are based on the 1st place solution repository:
https://github.com/bogoconic1/pii-detection-1st-place

Core approach in brief:
- Model the task as NER with DeBERTa-v3-large as the backbone
- Use diverse heads and training strategies (Multi-Sample Dropout, BiLSTM, distillation)
- Combine data augmentation and post-processing, then ensemble models to optimize F5

## Requirements
- Python 3.10+ (recommended)
- CUDA GPU (`run_full_experiment.sh` defaults to 4 GPUs)
- Linux/WSL/bash environment (scripts are bash)

## Quickstart
1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Prepare Kaggle datasets
   - Configure Kaggle API (`~/.kaggle/kaggle.json`)
   - Download data

```bash
bash setup_datasets.sh
```

3. Optional: configure Accelerate (multi-GPU/multi-process)

```bash
accelerate config
```

4. Quick test (trains a subset of folds)

```bash
bash run_full_experiment.sh quick
```

## Full Reproduction
Runs all stages (Multi-Dropout, BiLSTM, data-aug experiments, distillation).

```bash
bash run_full_experiment.sh train
```

To reduce GPU count, edit `CUDA_VISIBLE_DEVICES` and
`accelerate launch --num_processes` inside `run_full_experiment.sh`.

## Stage Runs
```bash
bash run_full_experiment.sh multidropout
bash run_full_experiment.sh bilstm
bash run_full_experiment.sh distil
bash run_full_experiment.sh exp
```

## Status & Help
```bash
bash run_full_experiment.sh status
bash run_full_experiment.sh --help
```

## Visualization
```bash
bash run_full_experiment.sh train --wandb
bash run_full_experiment.sh train --tensorboard
bash run_full_experiment.sh train --both
```

## Ensemble Eval / Inference
With trained models in `models/`:

```bash
python run_ensemble_eval.py
python run_ensemble_eval.py --optuna

python ensemble_inference.py --mode eval --n_trials 30
python ensemble_inference.py --mode predict --parallel --num_gpus 4
```

## Output Folders
- `data/`: datasets and processed data
- `models/`: trained models
- `logs/`, `tensorboard_logs/`: logs and visualization outputs
