import os
import torch
import argparse
import yaml
from typing import List
# 解决OpenMP库冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# 添加src目录到路径
import sys
sys.path.append('src')

from src.model import Transformer
from src.data_loader import build_vocabularies


class Translator:
    def __init__(self, config_path: str, checkpoint_path: str):
        self.config = self.load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = checkpoint_path
        
        # 加载词汇表和模型
        self.src_vocab, self.tgt_vocab = self.load_vocabularies()
        self.model = self.load_model()
        
        # 创建反向词汇表用于解码
        self.tgt_idx2word = {v: k for k, v in self.tgt_vocab.word2idx.items()}
        
        print("翻译器初始化完成!")
        print(f"源语言词汇表大小: {len(self.src_vocab)}")
        print(f"目标语言词汇表大小: {len(self.tgt_vocab)}")
    
    def load_config(self, config_path: str):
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
    
    def load_vocabularies(self):
        """加载词汇表"""
        data_dir = self.config['data']['data_dir']
        # 检查数据目录是否存在
        if not os.path.exists(data_dir):
            # 尝试相对路径
            data_dir = os.path.join(os.path.dirname(__file__), data_dir)
            if not os.path.exists(data_dir):
                raise FileNotFoundError(f"数据目录不存在: {data_dir}")
        
        train_src = os.path.join(data_dir, 'train.de')
        train_tgt = os.path.join(data_dir, 'train.en')
        
        # 检查文件是否存在
        if not os.path.exists(train_src) or not os.path.exists(train_tgt):
            # 创建示例数据用于测试
            print("警告: 训练数据文件不存在，创建示例词汇表")
            return self.create_sample_vocabularies()
        
        src_vocab, tgt_vocab = build_vocabularies(
            train_src, train_tgt,
            min_freq=self.config['data']['min_freq'],
            max_vocab_size=self.config['data']['max_vocab_size']
        )
        
        return src_vocab, tgt_vocab
    
    def create_sample_vocabularies(self):
        """创建示例词汇表（用于测试）"""
        from src.data_loader import Vocabulary
        
        src_vocab = Vocabulary()
        tgt_vocab = Vocabulary()
        
        # 添加一些示例词汇
        sample_src_words = ['das', 'ist', 'ein', 'test', 'haus', 'buch']
        sample_tgt_words = ['this', 'is', 'a', 'test', 'house', 'book']
        
        for word in sample_src_words:
            if word not in src_vocab.word2idx:
                src_vocab.word2idx[word] = src_vocab.count
                src_vocab.idx2word[src_vocab.count] = word
                src_vocab.count += 1
        
        for word in sample_tgt_words:
            if word not in tgt_vocab.word2idx:
                tgt_vocab.word2idx[word] = tgt_vocab.count
                tgt_vocab.idx2word[tgt_vocab.count] = word
                tgt_vocab.count += 1
        
        return src_vocab, tgt_vocab
    
    def load_model(self):
        """加载训练好的模型"""
        # 创建模型实例
        model = Transformer(
            src_vocab_size=len(self.src_vocab),
            tgt_vocab_size=len(self.tgt_vocab),
            d_model=self.config['model']['d_model'],
            nhead=self.config['model']['nhead'],
            num_encoder_layers=self.config['model']['num_encoder_layers'],
            num_decoder_layers=self.config['model']['num_decoder_layers'],
            dim_feedforward=self.config['model']['dim_feedforward'],
            dropout=self.config['model']['dropout'],
            max_seq_length=self.config['model']['max_seq_length']
        )
        
        # 检查检查点文件是否存在
        if not os.path.exists(self.checkpoint_path):
            # 尝试相对路径
            alt_path = os.path.join(os.path.dirname(__file__), self.checkpoint_path)
            if os.path.exists(alt_path):
                self.checkpoint_path = alt_path
            else:
                print(f"警告: 检查点文件 {self.checkpoint_path} 不存在，使用随机初始化模型")
                model.to(self.device)
                model.eval()
                return model
        
        # 加载检查点
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型检查点: {self.checkpoint_path}")
        
        model.to(self.device)
        model.eval()
        
        return model
    
    def preprocess_sentence(self, sentence: str, vocab: dict) -> torch.Tensor:
        """将句子转换为模型输入格式"""
        tokens = sentence.strip().split()[:self.config['model']['max_seq_length'] - 1]
        indices = [vocab.get(token, vocab['<unk>']) for token in tokens]
        indices = [vocab['<sos>']] + indices + [vocab['<eos>']]
        
        # 填充到最大长度
        while len(indices) < self.config['model']['max_seq_length']:
            indices.append(vocab['<pad>'])
        
        return torch.tensor(indices[:self.config['model']['max_seq_length']], dtype=torch.long).unsqueeze(0)
    
    def postprocess_output(self, indices: List[int]) -> str:
        """将输出索引转换为文本"""
        tokens = []
        for idx in indices:
            word = self.tgt_idx2word.get(idx, '<unk>')
            if word == '<eos>':
                break
            if word not in ['<sos>', '<pad>']:
                tokens.append(word)
        return ' '.join(tokens)
    
    def greedy_decode(self, src_tensor: torch.Tensor, max_length: int = 50) -> List[int]:
        """贪心解码算法"""
        with torch.no_grad():
            # 编码源句子
            memory = self.model.encode(src_tensor.to(self.device))
            
            # 初始化目标序列
            tgt_tensor = torch.tensor([[self.tgt_vocab.word2idx['<sos>']]], device=self.device)
            
            for i in range(max_length - 1):
                # 解码
                output = self.model.decode(tgt_tensor, memory)
                output = self.model.output_projection(output)
                
                # 获取下一个词
                next_word = output[:, -1, :].argmax(dim=-1)
                
                # 添加到目标序列
                tgt_tensor = torch.cat([tgt_tensor, next_word.unsqueeze(0)], dim=1)
                
                # 如果遇到EOS则停止
                if next_word.item() == self.tgt_vocab.word2idx['<eos>']:
                    break
            
            return tgt_tensor.squeeze(0).cpu().tolist()
    
    def translate(self, source_text: str, method: str = 'greedy') -> str:
        """翻译单个句子"""
        # 预处理输入
        src_tensor = self.preprocess_sentence(source_text, self.src_vocab.word2idx)
        
        # 解码
        if method == 'greedy':
            output_indices = self.greedy_decode(src_tensor)
        else:
            raise ValueError(f"不支持的解码方法: {method}")
        
        # 后处理输出
        translated_text = self.postprocess_output(output_indices)
        
        return translated_text
    
    def interactive_mode(self):
        """交互式翻译模式"""
        print("\n进入交互式翻译模式!")
        print("输入 'quit' 或 'exit' 退出")
        print("-" * 50)
        
        while True:
            try:
                source_text = input("\n输入要翻译的德语句子: ").strip()
                
                if source_text.lower() in ['quit', 'exit']:
                    print("再见!")
                    break
                
                if not source_text:
                    continue
                
                # 翻译
                translated_text = self.translate(source_text)
                
                # 显示结果
                print(f"\n德语: {source_text}")
                print(f"英语: {translated_text}")
                
            except KeyboardInterrupt:
                print("\n\n再见!")
                break
            except Exception as e:
                print(f"翻译时出错: {e}")


def main():
    parser = argparse.ArgumentParser(description='Transformer翻译接口')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--input', type=str, help='要翻译的句子（如果不提供则进入交互模式）')
    parser.add_argument('--method', type=str, default='greedy', choices=['greedy'], 
                       help='解码方法: greedy(贪心)')
    args = parser.parse_args()
    
    # 创建翻译器
    translator = Translator(args.config, args.checkpoint)
    
    if args.input:
        # 翻译单个句子
        translated = translator.translate(args.input, args.method)
        print(f"输入: {args.input}")
        print(f"翻译: {translated}")
    else:
        # 交互模式
        translator.interactive_mode()


if __name__ == '__main__':
    main()