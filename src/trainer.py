import torch
import torch.nn as nn
import math
import time
import os
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from typing import Dict, Any
from .utils import plot_training_curves


class TransformerTrainer:
    def __init__(self, model, train_loader, valid_loader, config: Dict[str, Any], device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.config = config
        self.device = device

        # 训练参数
        self.num_epochs = int(config['training']['num_epochs'])
        self.clip_grad = float(config['training']['clip_grad'])

        # 确保所有优化器参数都是正确的类型
        lr = float(config['training']['learning_rate'])
        betas = tuple(float(b) for b in config['training']['betas'])
        eps = float(config['training']['eps'])
        weight_decay = float(config['training']['weight_decay'])

        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )

        # 学习率调度器
        self.lr_scheduler = self.get_cosine_schedule_with_warmup()

        # 损失函数（忽略padding）
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)

        # 记录
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')

    def get_cosine_schedule_with_warmup(self):
        """带warmup的cosine学习率调度"""
        warmup_steps = int(self.config['training']['warmup_steps'])

        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(
                max(1, self.num_epochs * len(self.train_loader) - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(self.optimizer, lr_lambda)

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc='Training')

        for batch_idx, (src, tgt) in enumerate(progress_bar):
            src, tgt = src.to(self.device), tgt.to(self.device)

            # 准备decoder的输入和输出
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            # 创建mask
            src_mask = self.create_src_mask(src)
            tgt_mask = self.create_tgt_mask(tgt_input)

            self.optimizer.zero_grad()

            # 前向传播
            output = self.model(src, tgt_input, src_mask, tgt_mask)

            # 计算损失
            loss = self.criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)

            self.optimizer.step()
            self.lr_scheduler.step()

            total_loss += loss.item()

            if batch_idx % self.config['logging']['print_every'] == 0:
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        return total_loss / len(self.train_loader)

    def validate(self):
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for src, tgt in tqdm(self.valid_loader, desc='Validation'):
                src, tgt = src.to(self.device), tgt.to(self.device)

                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]

                src_mask = self.create_src_mask(src)
                tgt_mask = self.create_tgt_mask(tgt_input)

                output = self.model(src, tgt_input, src_mask, tgt_mask)
                loss = self.criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))

                total_loss += loss.item()

        return total_loss / len(self.valid_loader)

    def create_src_mask(self, src):
        """创建source mask"""
        return (src != 0).unsqueeze(1).unsqueeze(2)

    def create_tgt_mask(self, tgt):
        """创建target mask"""
        tgt_len = tgt.size(1)
        padding_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)

        look_ahead_mask = torch.triu(torch.ones(tgt_len, tgt_len, device=self.device), diagonal=1)
        look_ahead_mask = (look_ahead_mask == 0).unsqueeze(0).unsqueeze(1)

        return padding_mask & look_ahead_mask

    def train(self):
        print("开始训练Transformer模型...")

        for epoch in range(self.num_epochs):
            start_time = time.time()

            # 训练和验证
            train_loss = self.train_epoch()
            val_loss = self.validate()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            epoch_time = time.time() - start_time

            print(f'Epoch {epoch + 1}/{self.num_epochs} | '
                  f'Train Loss: {train_loss:.4f} | '
                  f'Val Loss: {val_loss:.4f} | '
                  f'Time: {epoch_time:.2f}s')

            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)

            # 定期保存
            if (epoch + 1) % self.config['logging']['save_every'] == 0:
                self.save_checkpoint(epoch)

        # 绘制训练曲线
        plot_training_curves(self.train_losses, self.val_losses,
                             os.path.join(self.config['logging']['save_dir'], 'training_curves.png'))

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': self.train_losses[-1],
            'val_loss': self.val_losses[-1],
            'config': self.config
        }

        filename = f"checkpoint_epoch_{epoch + 1}.pt"
        if is_best:
            filename = "best_model.pt"

        save_path = os.path.join(self.config['logging']['save_dir'], filename)
        torch.save(checkpoint, save_path)
        print(f"模型已保存: {save_path}")