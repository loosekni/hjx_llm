#!/bin/bash

# 设置随机种子
SEED=42

# 创建目录
mkdir -p logs
mkdir -p checkpoints

# 安装依赖
pip install -r requirements.txt

# 训练模型
echo "开始训练Transformer模型..."
python train.py --config configs/base.yaml --seed $SEED

echo "训练完成！"