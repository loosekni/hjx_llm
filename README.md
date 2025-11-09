# Transformer Neural Machine Translation

基于Transformer架构的神经机器翻译模型，支持德语到英语的翻译任务。

## 项目结构

## 环境要求

### 硬件要求
- **GPU**: 推荐NVIDIA GPU，至少8GB显存
- **内存**: 至少16GB RAM
- **存储**: 至少10GB可用空间

### 软件要求
- Python 3.8+
- PyTorch 1.9+
- CUDA 11.0+ (如果使用GPU)

## 快速开始

### 1. 安装依赖

```bash
# 克隆仓库
git clone <repository-url>
cd transformer-nmt

# 安装依赖
pip install -r requirements.txt

# 使用默认配置训练
bash scripts/run.sh

# 或直接运行Python脚本
python src/train.py --config configs/base.yaml --seed 42

# 设置随机种子为42，使用基础配置
python src/train.py \
    --config configs/base.yaml \
    --seed 42 \
    --batch_size 32 \
    --num_epochs 20 \
    --learning_rate 0.0003
