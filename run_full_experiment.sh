#!/bin/bash
#===============================================================================
# PII Detection 1st Place Solution - 完整复现实验脚本
#
# 硬件要求: 4x NVIDIA A800 80GB
# 预计总时间: 约 40-60 小时 (完整复现)
#
# 用法:
#   bash run_full_experiment.sh [stage] [options]
#
# Stages:
#   setup      - 环境检查和数据准备
#   train      - 训练所有模型
#   quick      - 快速测试 (只训练1折)
#   multidropout - 只训练Multi-Dropout模型
#   bilstm     - 只训练BiLSTM模型
#   distil     - 只训练蒸馏模型
#   exp        - 只训练数据增强实验
#
# Options:
#   --wandb    - 启用WandB可视化
#   --tensorboard - 启用TensorBoard可视化
#   --both     - 同时启用WandB和TensorBoard
#===============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 项目根目录
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# 默认配置
STAGE=${1:-"quick"}
VIS_MODE="none"
WANDB_PROJECT="pii-detection-1st-place"
WANDB_ENTITY=""  # 设置你的wandb用户名或团队名

# 解析选项
for arg in "$@"; do
    case $arg in
        --wandb)
            VIS_MODE="wandb"
            ;;
        --tensorboard)
            VIS_MODE="tensorboard"
            ;;
        --both)
            VIS_MODE="all"
            ;;
    esac
done

#===============================================================================
# 辅助函数
#===============================================================================

log_info() {
    echo -e "${BLUE}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $(date '+%Y-%m-%d %H:%M:%S') - $1"
}

print_header() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║  $1"
    echo "╚══════════════════════════════════════════════════════════════════╝"
    echo ""
}

get_report_to() {
    case $VIS_MODE in
        "wandb")
            echo "wandb"
            ;;
        "tensorboard")
            echo "tensorboard"
            ;;
        "all")
            echo "wandb,tensorboard"
            ;;
        *)
            echo "none"
            ;;
    esac
}

# 检查模型是否已训练完成
# 判断标准: 目录存在且包含 model.safetensors 或 pytorch_model.bin
is_model_trained() {
    local model_dir=$1
    if [ -d "$model_dir" ]; then
        if [ -f "$model_dir/model.safetensors" ] || [ -f "$model_dir/pytorch_model.bin" ]; then
            return 0  # 已完成
        fi
    fi
    return 1  # 未完成
}

# 扫描并显示已训练完成的模型
scan_trained_models() {
    print_header "扫描已完成的模型"

    local trained_count=0
    local pending_count=0

    echo "Multi-Dropout 模型:"
    for fold in 0 1 2 3; do
        local model_dir="models/multidropouts-${fold}-lr8e-05"
        if is_model_trained "$model_dir"; then
            echo -e "  ${GREEN}✓${NC} Fold $fold: $model_dir"
            trained_count=$((trained_count + 1))
        else
            echo -e "  ${YELLOW}○${NC} Fold $fold: $model_dir (待训练)"
            pending_count=$((pending_count + 1))
        fi
    done

    echo ""
    echo "BiLSTM 模型:"
    for fold in 0 1 2 3; do
        local model_dir="models/bilstm-fold${fold}-seed42-maxlen2048"
        if is_model_trained "$model_dir"; then
            echo -e "  ${GREEN}✓${NC} Fold $fold: $model_dir"
            trained_count=$((trained_count + 1))
        else
            echo -e "  ${YELLOW}○${NC} Fold $fold: $model_dir (待训练)"
            pending_count=$((pending_count + 1))
        fi
    done

    echo ""
    echo "知识蒸馏模型:"
    for fold in 0 1 2 3; do
        local model_dir="models/distil-fold${fold}"
        if is_model_trained "$model_dir"; then
            echo -e "  ${GREEN}✓${NC} Fold $fold: $model_dir"
            trained_count=$((trained_count + 1))
        else
            echo -e "  ${YELLOW}○${NC} Fold $fold: $model_dir (待训练)"
            pending_count=$((pending_count + 1))
        fi
    done

    echo ""
    echo "数据增强实验模型:"
    # exp073 模型目录
    local exp073_dir="models/exp073_train_42_0"
    if is_model_trained "$exp073_dir"; then
        echo -e "  ${GREEN}✓${NC} Exp073: $exp073_dir"
        trained_count=$((trained_count + 1))
    else
        echo -e "  ${YELLOW}○${NC} Exp073: $exp073_dir (待训练)"
        pending_count=$((pending_count + 1))
    fi

    # exp076 模型目录
    local exp076_dir="models/exp076_train_42_0"
    if is_model_trained "$exp076_dir"; then
        echo -e "  ${GREEN}✓${NC} Exp076: $exp076_dir"
        trained_count=$((trained_count + 1))
    else
        echo -e "  ${YELLOW}○${NC} Exp076: $exp076_dir (待训练)"
        pending_count=$((pending_count + 1))
    fi

    echo ""
    log_info "已完成: $trained_count 个模型, 待训练: $pending_count 个模型"
}

#===============================================================================
# 环境设置
#===============================================================================

setup_environment() {
    print_header "环境配置"

    # 设置环境变量
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    export TOKENIZERS_PARALLELISM=false
    export WANDB_PROJECT=$WANDB_PROJECT
    export WANDB_WATCH=false
    export WANDB_LOG_MODEL=false

    # NCCL 配置 - 增加超时时间，避免训练结束时的同步超时
    export NCCL_TIMEOUT=3600          # 1小时超时
    export TORCH_NCCL_BLOCKING_WAIT=1
    export NCCL_ASYNC_ERROR_HANDLING=1

    # 创建必要目录
    mkdir -p models logs tensorboard_logs

    # 检查GPU
    log_info "检查GPU配置..."
    nvidia-smi --query-gpu=index,name,memory.total --format=csv

    # 检查数据
    log_info "检查数据文件..."
    if [ ! -f "data/pii-detection-removal-from-educational-data/train.json" ]; then
        log_error "训练数据不存在！请先运行数据准备脚本。"
        exit 1
    fi

    # 初始化可视化工具
    if [ "$VIS_MODE" = "wandb" ] || [ "$VIS_MODE" = "all" ]; then
        log_info "初始化WandB..."
        wandb login --relogin 2>/dev/null || log_warning "WandB登录失败，请手动运行 'wandb login'"
    fi

    if [ "$VIS_MODE" = "tensorboard" ] || [ "$VIS_MODE" = "all" ]; then
        log_info "TensorBoard日志目录: $PROJECT_DIR/tensorboard_logs"
        log_info "启动TensorBoard: tensorboard --logdir=$PROJECT_DIR/tensorboard_logs --port=6006"
    fi

    log_success "环境配置完成"
}

#===============================================================================
# 训练函数
#===============================================================================

train_multidropout() {
    local fold=$1
    local report_to=$(get_report_to)

    local output_dir="models/multidropouts-${fold}-lr8e-05"
    local run_name="multidropout-fold${fold}"
    local log_file="logs/multidropout-fold${fold}-$(date +%y%m%d_%H%M).log"

    # 检查是否已训练完成
    if is_model_trained "$output_dir"; then
        log_info "Multi-Dropout Fold $fold 已存在，跳过训练: $output_dir"
        return 0
    fi

    print_header "训练 Multi-Dropout 模型 - Fold $fold"

    log_info "输出目录: $output_dir"
    log_info "日志文件: $log_file"
    log_info "可视化: $report_to"

    # 如果使用wandb，设置离线模式以避免权限问题
    if [[ "$report_to" == *"wandb"* ]]; then
        export WANDB_MODE=${WANDB_MODE:-"offline"}
        log_info "WandB模式: $WANDB_MODE (设置 WANDB_MODE=online 启用在线同步)"
    fi

    accelerate launch --num_processes 4 deberta-multi-dropouts.py \
        --output_dir "$output_dir" \
        --validation_fold $fold \
        --model_path "microsoft/deberta-v3-large" \
        --max_length 2048 \
        --learning_rate 0.00008 \
        --per_device_train_batch_size 8 \
        --per_device_eval_batch_size 8 \
        --num_train_epochs 10 \
        --save_steps 50 \
        --o_weight 0.05 \
        --model_name "$run_name" \
        --hash "maxlen_2048" \
        --peft false \
        --seed 42 \
        --adv_mode epoch \
        --adv_start 100 \
        --loss ce \
        --report_to "$report_to" \
        --run_name "$run_name" \
        2>&1 | tee "$log_file"

    # 检查训练是否成功
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        log_error "Multi-Dropout Fold $fold 训练失败!"
        log_error "请检查日志文件: $log_file"
        return 1
    fi

    log_success "Multi-Dropout Fold $fold 训练完成"
}

train_bilstm() {
    local fold=$1
    local seed=${2:-42}
    local report_to=$(get_report_to)

    local output_dir="models/bilstm-fold${fold}-seed${seed}-maxlen2048"
    local run_name="bilstm-fold${fold}"
    local log_file="logs/bilstm-fold${fold}-$(date +%y%m%d_%H%M).log"

    # 检查是否已训练完成
    if is_model_trained "$output_dir"; then
        log_info "BiLSTM Fold $fold 已存在，跳过训练: $output_dir"
        return 0
    fi

    print_header "训练 BiLSTM 模型 - Fold $fold"

    log_info "输出目录: $output_dir"
    log_info "日志文件: $log_file"
    log_info "可视化: $report_to"

    # 如果使用wandb，设置离线模式以避免权限问题
    if [[ "$report_to" == *"wandb"* ]]; then
        export WANDB_MODE=${WANDB_MODE:-"offline"}
        log_info "WandB模式: $WANDB_MODE (设置 WANDB_MODE=online 启用在线同步)"
    fi

    accelerate launch --num_processes 4 --multi_gpu deberta-BiLSTM.py \
        --output_dir "$output_dir" \
        --validation_fold $fold \
        --model_path "microsoft/deberta-v3-large" \
        --max_length 2048 \
        --learning_rate 0.00007 \
        --per_device_train_batch_size 8 \
        --per_device_eval_batch_size 8 \
        --num_train_epochs 4 \
        --save_steps 100 \
        --o_weight 0.05 \
        --seed $seed \
        --adv_mode epoch \
        --adv_start 100 \
        --loss ce \
        --smoke_test 0 \
        --fullfit 0 \
        --report_to "$report_to" \
        --run_name "$run_name" \
        2>&1 | tee "$log_file"

    # 检查训练是否成功
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        log_error "BiLSTM Fold $fold 训练失败!"
        log_error "请检查日志文件: $log_file"
        return 1
    fi

    log_success "BiLSTM Fold $fold 训练完成"
}

train_distillation() {
    local fold=$1
    local teacher_path=${2:-"models/multidropouts-0-lr8e-05"}
    local report_to=$(get_report_to)

    local output_dir="models/distil-fold${fold}"
    local run_name="distil-fold${fold}"
    local log_file="logs/distil-fold${fold}-$(date +%y%m%d_%H%M).log"

    # 检查是否已训练完成
    if is_model_trained "$output_dir"; then
        log_info "知识蒸馏 Fold $fold 已存在，跳过训练: $output_dir"
        return 0
    fi

    print_header "训练知识蒸馏模型 - Fold $fold"

    if [ ! -d "$teacher_path" ]; then
        log_error "教师模型不存在: $teacher_path"
        log_error "请先训练Multi-Dropout模型!"
        return 1
    fi

    log_info "教师模型: $teacher_path"
    log_info "输出目录: $output_dir"
    log_info "日志文件: $log_file"
    log_info "可视化: $report_to"

    # 如果使用wandb，设置离线模式以避免权限问题
    if [[ "$report_to" == *"wandb"* ]]; then
        export WANDB_MODE=${WANDB_MODE:-"offline"}
        log_info "WandB模式: $WANDB_MODE (设置 WANDB_MODE=online 启用在线同步)"
    fi

    accelerate launch --num_processes 4 distillation.py \
        --output_dir "$output_dir" \
        --teacher "$teacher_path" \
        --validation_fold $fold \
        --model_path "microsoft/deberta-v3-large" \
        --max_length 2048 \
        --learning_rate 0.00002 \
        --per_device_train_batch_size 6 \
        --per_device_eval_batch_size 6 \
        --num_train_epochs 10 \
        --save_steps 100 \
        --o_weight 0.05 \
        --model_name "distil-fold${fold}" \
        --hash "distil" \
        --seed 42 \
        --smoke_test 0 \
        --fullfit 0 \
        --report_to "$report_to" \
        --run_name "$run_name" \
        2>&1 | tee "$log_file"

    # 检查训练是否成功
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        log_error "知识蒸馏 Fold $fold 训练失败!"
        log_error "请检查日志文件: $log_file"
        return 1
    fi

    log_success "知识蒸馏 Fold $fold 训练完成"
}

train_exp073() {
    local report_to=$(get_report_to)

    # exp073 的输出目录: models/exp073_train_42_0
    local output_dir="models/exp073_train_42_0"
    local log_file="logs/exp073-$(date +%y%m%d_%H%M).log"

    # 检查是否已训练完成
    if is_model_trained "$output_dir"; then
        log_info "Exp073 已存在，跳过训练: $output_dir"
        return 0
    fi

    print_header "训练 Exp073 (Name Swap Augmentation)"

    log_info "输出目录: $output_dir"
    log_info "日志文件: $log_file"
    log_info "可视化: $report_to"

    # 如果使用wandb，设置离线模式以避免权限问题
    if [[ "$report_to" == *"wandb"* ]]; then
        export WANDB_MODE=${WANDB_MODE:-"offline"}
        log_info "WandB模式: $WANDB_MODE (设置 WANDB_MODE=online 启用在线同步)"
    fi

    python train_exp073.py 2>&1 | tee "$log_file"

    # 检查训练是否成功
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        log_error "Exp073 训练失败!"
        log_error "请检查日志文件: $log_file"
        return 1
    fi

    log_success "Exp073 训练完成"
}

train_exp076() {
    local report_to=$(get_report_to)

    # exp076 的输出目录: models/exp076_train_42_0
    local output_dir="models/exp076_train_42_0"
    local log_file="logs/exp076-$(date +%y%m%d_%H%M).log"

    # 检查是否已训练完成
    if is_model_trained "$output_dir"; then
        log_info "Exp076 已存在，跳过训练: $output_dir"
        return 0
    fi

    print_header "训练 Exp076 (Random Name Addition)"

    log_info "输出目录: $output_dir"
    log_info "日志文件: $log_file"
    log_info "可视化: $report_to"

    # 如果使用wandb，设置离线模式以避免权限问题
    if [[ "$report_to" == *"wandb"* ]]; then
        export WANDB_MODE=${WANDB_MODE:-"offline"}
        log_info "WandB模式: $WANDB_MODE (设置 WANDB_MODE=online 启用在线同步)"
    fi

    python train_exp076.py 2>&1 | tee "$log_file"

    # 检查训练是否成功
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        log_error "Exp076 训练失败!"
        log_error "请检查日志文件: $log_file"
        return 1
    fi

    log_success "Exp076 训练完成"
}

#===============================================================================
# 主流程
#===============================================================================

run_quick_test() {
    print_header "快速测试模式 (单折)"

    log_info "训练 Multi-Dropout Fold 0..."
    train_multidropout 0

    log_info "训练 BiLSTM Fold 0..."
    train_bilstm 0

    log_success "快速测试完成!"
}

run_full_training() {
    print_header "完整训练流程"

    # 扫描已完成的模型
    scan_trained_models

    local start_time=$(date +%s)

    # 阶段1: Multi-Dropout (4 folds)
    log_info "阶段 1/4: 训练 Multi-Dropout 模型 (4 folds)"
    for fold in 0 1 2 3; do
        train_multidropout $fold
    done

    # 阶段2: BiLSTM (4 folds)
    log_info "阶段 2/4: 训练 BiLSTM 模型 (4 folds)"
    for fold in 0 1 2 3; do
        train_bilstm $fold
    done

    # 阶段3: 数据增强实验
    log_info "阶段 3/4: 训练数据增强实验"
    train_exp073
    train_exp076

    # 阶段4: 知识蒸馏
    log_info "阶段 4/4: 训练知识蒸馏模型"
    for fold in 0 1 2 3; do
        train_distillation $fold "models/multidropouts-${fold}-lr8e-05"
    done

    local end_time=$(date +%s)
    local duration=$((end_time - start_time))
    local hours=$((duration / 3600))
    local minutes=$(((duration % 3600) / 60))

    print_header "训练完成!"
    log_success "总耗时: ${hours}小时 ${minutes}分钟"

    # 列出所有模型
    log_info "已训练的模型:"
    ls -la models/
}

#===============================================================================
# 帮助信息
#===============================================================================

show_help() {
    echo "
PII Detection 1st Place Solution - 完整复现实验脚本

用法:
    bash run_full_experiment.sh [stage] [options]

Stages:
    setup         环境检查和数据准备
    status        查看已训练模型状态 (不启动训练)
    quick         快速测试 (只训练1折 Multi-Dropout + BiLSTM)
    train         训练所有模型 (完整复现，自动跳过已完成的模型)
    multidropout  只训练Multi-Dropout模型 (4 folds)
    bilstm        只训练BiLSTM模型 (4 folds)
    distil        只训练蒸馏模型 (需要先有教师模型)
    exp           只训练数据增强实验 (exp073 + exp076)

Options:
    --wandb       启用WandB可视化
    --tensorboard 启用TensorBoard可视化
    --both        同时启用WandB和TensorBoard

特性:
    - 自动检测已训练完成的模型并跳过
    - 支持断点续训，可随时中断后继续

示例:
    # 查看当前训练状态
    bash run_full_experiment.sh status

    # 快速测试
    bash run_full_experiment.sh quick

    # 启用WandB可视化进行完整训练 (自动跳过已完成的模型)
    bash run_full_experiment.sh train --wandb

    # 只训练Multi-Dropout模型并使用TensorBoard
    bash run_full_experiment.sh multidropout --tensorboard

可视化:
    WandB:       登录后在 https://wandb.ai 查看
    TensorBoard: tensorboard --logdir=tensorboard_logs --port=6006
"
}

#===============================================================================
# 主入口
#===============================================================================

main() {
    print_header "PII Detection 1st Place Solution 复现实验"

    log_info "Stage: $STAGE"
    log_info "Visualization: $VIS_MODE"

    case $STAGE in
        "setup")
            setup_environment
            ;;
        "status")
            scan_trained_models
            ;;
        "quick")
            setup_environment
            run_quick_test
            ;;
        "train")
            setup_environment
            run_full_training
            ;;
        "multidropout")
            setup_environment
            for fold in 0 1 2 3; do
                train_multidropout $fold
            done
            ;;
        "bilstm")
            setup_environment
            for fold in 0 1 2 3; do
                train_bilstm $fold
            done
            ;;
        "distil")
            setup_environment
            for fold in 0 1 2 3; do
                train_distillation $fold
            done
            ;;
        "exp")
            setup_environment
            train_exp073
            train_exp076
            ;;
        "help"|"-h"|"--help")
            show_help
            ;;
        *)
            log_error "未知的stage: $STAGE"
            show_help
            exit 1
            ;;
    esac
}

# 运行主函数
main
