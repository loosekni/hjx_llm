import os
import torch
import yaml
import argparse
import math
from src.model import Transformer
from src.data_loader import get_data_loaders
from src.trainer import TransformerTrainer


def load_config(config_path):
    """加载并验证配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 确保数值类型的配置项是正确的类型
    config['model']['d_model'] = int(config['model']['d_model'])
    config['model']['nhead'] = int(config['model']['nhead'])
    config['model']['num_encoder_layers'] = int(config['model']['num_encoder_layers'])
    config['model']['num_decoder_layers'] = int(config['model']['num_decoder_layers'])
    config['model']['dim_feedforward'] = int(config['model']['dim_feedforward'])
    config['model']['dropout'] = float(config['model']['dropout'])
    config['model']['max_seq_length'] = int(config['model']['max_seq_length'])

    config['training']['batch_size'] = int(config['training']['batch_size'])
    config['training']['num_epochs'] = int(config['training']['num_epochs'])
    config['training']['learning_rate'] = float(config['training']['learning_rate'])
    config['training']['betas'] = [float(b) for b in config['training']['betas']]
    config['training']['eps'] = float(config['training']['eps'])
    config['training']['weight_decay'] = float(config['training']['weight_decay'])
    config['training']['clip_grad'] = float(config['training']['clip_grad'])
    config['training']['warmup_steps'] = int(config['training']['warmup_steps'])

    config['data']['min_freq'] = int(config['data']['min_freq'])
    config['data']['max_vocab_size'] = int(config['data']['max_vocab_size'])

    config['logging']['print_every'] = int(config['logging']['print_every'])
    config['logging']['save_every'] = int(config['logging']['save_every'])

    return config


def main():
    parser = argparse.ArgumentParser(description='Transformer训练脚本')
    parser.add_argument('--config', type=str, default='configs/base.yaml', help='配置文件路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # 加载配置
    config = load_config(args.config)

    # 创建目录
    os.makedirs(config['logging']['log_dir'], exist_ok=True)
    os.makedirs(config['logging']['save_dir'], exist_ok=True)

    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 加载数据
    print('加载数据...')
    train_loader, valid_loader, src_vocab, tgt_vocab = get_data_loaders(
        config['data']['data_dir'],
        batch_size=config['training']['batch_size'],
        max_length=config['model']['max_seq_length'],
        min_freq=config['data']['min_freq'],
        max_vocab_size=config['data']['max_vocab_size']
    )

    print(f'源语言词汇表大小: {len(src_vocab)}')
    print(f'目标语言词汇表大小: {len(tgt_vocab)}')
    print(f'训练集大小: {len(train_loader.dataset)}')
    print(f'验证集大小: {len(valid_loader.dataset)}')

    # 创建模型
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=config['model']['d_model'],
        nhead=config['model']['nhead'],
        num_encoder_layers=config['model']['num_encoder_layers'],
        num_decoder_layers=config['model']['num_decoder_layers'],
        dim_feedforward=config['model']['dim_feedforward'],
        dropout=config['model']['dropout'],
        max_seq_length=config['model']['max_seq_length']
    )

    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'总参数数: {total_params:,}')
    print(f'可训练参数数: {trainable_params:,}')

    # 创建训练器并开始训练
    trainer = TransformerTrainer(model, train_loader, valid_loader, config, device)
    trainer.train()


if __name__ == '__main__':
    main()