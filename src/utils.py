import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from typing import Tuple


def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    """生成正弦位置编码"""
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                         (-math.log(10000.0) / d_model))

    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


def create_padding_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """创建padding mask"""
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def create_look_ahead_mask(seq_len: int) -> torch.Tensor:
    """创建look-ahead mask用于decoder"""
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    return mask == 1


def plot_training_curves(train_losses: list, val_losses: list, save_path: str):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()