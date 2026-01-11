# Kaggle PII Data Detection

[中文] | [English](README_EN.md)

## 项目简介与解决思路
本项目面向 Kaggle 竞赛
“PII Data Detection”：
https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data

建模思路与代码实现参考了 1st place 方案仓库：
https://github.com/bogoconic1/pii-detection-1st-place

核心思路简述：
- 将任务建模为 NER，使用 DeBERTa-v3-large 作为主干
- 采用多种头部与训练策略提升多样性（Multi-Sample Dropout、BiLSTM、蒸馏）
- 结合数据增强与后处理规则，最终进行多模型集成以优化 F5 指标

## 环境要求
- Python 3.10+（建议）
- CUDA GPU（`run_full_experiment.sh` 默认 4 卡并行）
- Linux/WSL/bash 环境（启动脚本为 bash）

## 快速开始
1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 准备 Kaggle 数据
   - 配置 Kaggle API（将 `kaggle.json` 放到 `~/.kaggle/`）
   - 下载数据

```bash
bash setup_datasets.sh
```

3. 可选：配置 Accelerate（多卡/多进程）

```bash
accelerate config
```

4. 快速测试（只训练少量折）

```bash
bash run_full_experiment.sh quick
```

## 完整复现
完整训练包含 Multi-Dropout、BiLSTM、数据增强实验、蒸馏四个阶段（耗时较长）。

```bash
bash run_full_experiment.sh train
```

如需减少 GPU 数或调整并行数，请修改 `run_full_experiment.sh` 中的
`CUDA_VISIBLE_DEVICES` 与 `accelerate launch --num_processes` 参数。

## 分阶段训练
```bash
bash run_full_experiment.sh multidropout
bash run_full_experiment.sh bilstm
bash run_full_experiment.sh distil
bash run_full_experiment.sh exp
```

## 状态查看与帮助
```bash
bash run_full_experiment.sh status
bash run_full_experiment.sh --help
```

## 可视化开关
```bash
bash run_full_experiment.sh train --wandb
bash run_full_experiment.sh train --tensorboard
bash run_full_experiment.sh train --both
```

## 集成评估与推理
在已有模型权重（`models/`）的前提下：

```bash
# 轻量评估（等权）
python run_ensemble_eval.py

# Optuna 搜索权重
python run_ensemble_eval.py --optuna

# 集成推理/评估
python ensemble_inference.py --mode eval --n_trials 30
python ensemble_inference.py --mode predict --parallel --num_gpus 4
```

## 输出目录约定
- `data/`：数据集与预处理数据
- `models/`：训练产物
- `logs/`、`tensorboard_logs/`：日志与可视化输出
