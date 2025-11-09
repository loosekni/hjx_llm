import os
import torch
import yaml
import argparse
import time
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
# 解决OpenMP库冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# 添加src目录到路径
import sys
sys.path.append('src')

from src.model import Transformer
from src.data_loader import get_data_loaders
from src.trainer import TransformerTrainer


class AblationStudy:
    def __init__(self, config_path, device):
        self.config = self.load_config(config_path)
        self.device = device
        self.results = defaultdict(dict)
        
    def load_config(self, config_path):
        """加载配置文件"""
        # 检查文件是否存在，如果不存在则尝试其他可能的位置
        if not os.path.exists(config_path):
            # 尝试在项目根目录下查找
            alt_path = os.path.join(os.path.dirname(__file__), config_path)
            if os.path.exists(alt_path):
                config_path = alt_path
            else:
                # 尝试在configs目录下查找
                alt_path = os.path.join(os.path.dirname(__file__), 'configs', os.path.basename(config_path))
                if os.path.exists(alt_path):
                    config_path = alt_path
                else:
                    raise FileNotFoundError(f"找不到配置文件: {config_path}")
        
        print(f"加载配置文件: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def create_ablation_configs(self):
        """创建不同的消融实验配置"""
        ablation_configs = {
            'baseline': {
                'desc': '完整模型（基线）',
                'changes': {}
            },
            'no_positional_encoding': {
                'desc': '无位置编码',
                'changes': {'positional_encoding': 'zero'}
            },
            'reduced_attention_heads': {
                'desc': '注意力头数减半',
                'changes': {'nhead': max(1, self.config['model']['nhead'] // 2)}
            },
            'reduced_layers': {
                'desc': '编码器/解码器层数减半',
                'changes': {
                    'num_encoder_layers': max(1, self.config['model']['num_encoder_layers'] // 2),
                    'num_decoder_layers': max(1, self.config['model']['num_decoder_layers'] // 2)
                }
            },
            'reduced_ffn_dim': {
                'desc': '前馈网络维度减半',
                'changes': {'dim_feedforward': max(128, self.config['model']['dim_feedforward'] // 2)}
            },
            'increased_dropout': {
                'desc': '增加dropout率',
                'changes': {'dropout': min(0.5, self.config['model']['dropout'] * 2)}
            },
            'smaller_model': {
                'desc': '更小的模型尺寸',
                'changes': {
                    'd_model': max(64, self.config['model']['d_model'] // 2),
                    'dim_feedforward': max(128, self.config['model']['dim_feedforward'] // 2)
                }
            }
        }
        return ablation_configs
    
    def modify_model_for_ablation(self, model, ablation_type, changes):
        """根据消融类型修改模型"""
        if ablation_type == 'no_positional_encoding':
            # 将位置编码置零
            print("将位置编码置零")
            model.positional_encoding.data = torch.zeros_like(model.positional_encoding)
        
        return model
    
    def run_single_experiment(self, config_name, ablation_config, num_epochs=3):
        """运行单个消融实验"""
        print(f"\n{'='*50}")
        print(f"运行消融实验: {ablation_config['desc']}")
        print(f"{'='*50}")
        
        try:
            # 复制基础配置
            exp_config = self.config.copy()
            
            # 应用修改
            for key, value in ablation_config['changes'].items():
                if key in exp_config['model']:
                    old_value = exp_config['model'][key]
                    exp_config['model'][key] = value
                    print(f"修改模型参数 {key}: {old_value} -> {value}")
            
            # 加载数据
            print("加载数据...")
            train_loader, valid_loader, src_vocab, tgt_vocab = get_data_loaders(
                exp_config['data']['data_dir'],
                batch_size=exp_config['training']['batch_size'],
                max_length=exp_config['model']['max_seq_length'],
                min_freq=exp_config['data']['min_freq'],
                max_vocab_size=exp_config['data']['max_vocab_size']
            )
            
            print(f'源语言词汇表大小: {len(src_vocab)}')
            print(f'目标语言词汇表大小: {len(tgt_vocab)}')
            
            # 创建模型
            model = Transformer(
                src_vocab_size=len(src_vocab),
                tgt_vocab_size=len(tgt_vocab),
                d_model=exp_config['model']['d_model'],
                nhead=exp_config['model']['nhead'],
                num_encoder_layers=exp_config['model']['num_encoder_layers'],
                num_decoder_layers=exp_config['model']['num_decoder_layers'],
                dim_feedforward=exp_config['model']['dim_feedforward'],
                dropout=exp_config['model']['dropout'],
                max_seq_length=exp_config['model']['max_seq_length']
            )
            
            # 特殊修改（如位置编码置零）
            model = self.modify_model_for_ablation(model, config_name, ablation_config['changes'])
            
            # 修改训练配置（缩短训练时间）
            exp_config['training']['num_epochs'] = num_epochs
            
            # 创建训练器
            trainer = TransformerTrainer(model, train_loader, valid_loader, exp_config, self.device)
            
            # 运行训练
            start_time = time.time()
            
            final_train_losses = []
            final_val_losses = []
            
            for epoch in range(num_epochs):
                train_loss = trainer.train_epoch()
                val_loss = trainer.validate()
                
                final_train_losses.append(train_loss)
                final_val_losses.append(val_loss)
                
                print(f'Epoch {epoch+1}/{num_epochs} | '
                      f'Train Loss: {train_loss:.4f} | '
                      f'Val Loss: {val_loss:.4f}')
            
            training_time = time.time() - start_time
            
            # 记录结果
            self.results[config_name] = {
                'description': ablation_config['desc'],
                'final_train_loss': final_train_losses[-1],
                'final_val_loss': final_val_losses[-1],
                'best_val_loss': min(final_val_losses),
                'training_time': training_time,
                'train_losses': final_train_losses,
                'val_losses': final_val_losses,
                'config_changes': ablation_config['changes']
            }
            
            return self.results[config_name]
            
        except Exception as e:
            print(f"实验 {config_name} 失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run_all_experiments(self, num_epochs=3):
        """运行所有消融实验"""
        ablation_configs = self.create_ablation_configs()
        
        for config_name, ablation_config in ablation_configs.items():
            result = self.run_single_experiment(config_name, ablation_config, num_epochs)
            if result is None:
                print(f"跳过 {config_name} 由于错误")
        
        self.analyze_results()
    
    def analyze_results(self):
        """分析并可视化结果"""
        if not self.results:
            print("没有可用的实验结果")
            return
            
        print(f"\n{'='*60}")
        print("消融实验结果汇总")
        print(f"{'='*60}")
        
        # 打印结果表格
        print(f"\n{'配置名称':<25} {'描述':<30} {'最佳验证损失':<15} {'训练时间(s)':<12} {'相对性能(%)':<15}")
        print('-'*100)
        
        baseline_loss = self.results.get('baseline', {}).get('best_val_loss', float('inf'))
        if baseline_loss == float('inf'):
            baseline_loss = min(result['best_val_loss'] for result in self.results.values())
        
        for config_name, result in self.results.items():
            relative_perf = (result['best_val_loss'] - baseline_loss) / baseline_loss * 100
            print(f"{config_name:<25} {result['description']:<30} {result['best_val_loss']:<15.4f} "
                  f"{result['training_time']:<12.1f} {relative_perf:+.1f}%")
        
        # 绘制损失曲线
        self.plot_results()
        
        # 保存结果
        self.save_results()
    
    def plot_results(self):
        """绘制消融实验结果图"""
        if not self.results:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 训练损失
        for config_name, result in self.results.items():
            ax1.plot(result['train_losses'], label=result['description'], marker='o', markersize=3)
        
        ax1.set_title('训练损失 - 消融实验')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 验证损失
        for config_name, result in self.results.items():
            ax2.plot(result['val_losses'], label=result['description'], marker='s', markersize=3)
        
        ax2.set_title('验证损失 - 消融实验')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('损失')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ablation_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self):
        """保存结果到文件"""
        if not self.results:
            return
            
        import json
        
        # 转换为可序列化的格式
        serializable_results = {}
        for config_name, result in self.results.items():
            serializable_results[config_name] = {
                'description': result['description'],
                'final_train_loss': float(result['final_train_loss']),
                'final_val_loss': float(result['final_val_loss']),
                'best_val_loss': float(result['best_val_loss']),
                'training_time': float(result['training_time']),
                'train_losses': [float(x) for x in result['train_losses']],
                'val_losses': [float(x) for x in result['val_losses']],
                'config_changes': result['config_changes']
            }
        
        with open('ablation_results.json', 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n结果已保存到: ablation_results.json 和 ablation_results.png")


def main():
    parser = argparse.ArgumentParser(description='Transformer消融实验')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=3, help='每个实验的训练轮数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 运行消融实验
    ablation_study = AblationStudy(args.config, device)
    ablation_study.run_all_experiments(num_epochs=args.epochs)


if __name__ == '__main__':
    main()