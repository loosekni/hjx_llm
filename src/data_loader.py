import os
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader


class TranslationDataset(Dataset):
    def __init__(self, src_file: str, tgt_file: str, src_vocab: dict, tgt_vocab: dict,
                 max_length: int = 100):
        self.src_sentences = self.load_sentences(src_file)
        self.tgt_sentences = self.load_sentences(tgt_file)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_length = max_length

        assert len(self.src_sentences) == len(self.tgt_sentences)

    def load_sentences(self, file_path: str) -> list:
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]

    def sentence_to_indices(self, sentence: str, vocab: dict) -> list:
        tokens = sentence.split()[:self.max_length - 1]  # 留一个位置给EOS
        indices = [vocab.get(token, vocab['<unk>']) for token in tokens]
        indices.append(vocab['<eos>'])

        # 填充到最大长度
        while len(indices) < self.max_length:
            indices.append(vocab['<pad>'])

        return indices[:self.max_length]

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src_sentence = self.src_sentences[idx]
        tgt_sentence = self.tgt_sentences[idx]

        src_indices = self.sentence_to_indices(src_sentence, self.src_vocab)
        tgt_indices = self.sentence_to_indices(tgt_sentence, self.tgt_vocab)

        return (torch.tensor(src_indices, dtype=torch.long),
                torch.tensor(tgt_indices, dtype=torch.long))


class Vocabulary:
    def __init__(self):
        self.word2idx = {'<pad>': 0, '<unk>': 1, '<sos>': 2, '<eos>': 3}
        self.idx2word = {0: '<pad>', 1: '<unk>', 2: '<sos>', 3: '<eos>'}
        self.count = 4

    def build_vocab(self, sentences: list, min_freq: int = 2, max_size: int = 10000):
        counter = Counter()
        for sentence in sentences:
            tokens = sentence.split()
            counter.update(tokens)

        # 添加高频词到词汇表
        for word, freq in counter.most_common(max_size):
            if freq >= min_freq and word not in self.word2idx:
                self.word2idx[word] = self.count
                self.idx2word[self.count] = word
                self.count += 1

    def __len__(self):
        return self.count


def build_vocabularies(src_file: str, tgt_file: str, min_freq: int = 2, max_vocab_size: int = 10000):
    """构建源语言和目标语言的词汇表"""
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()

    # 加载句子
    with open(src_file, 'r', encoding='utf-8') as f:
        src_sentences = [line.strip() for line in f if line.strip()]
    with open(tgt_file, 'r', encoding='utf-8') as f:
        tgt_sentences = [line.strip() for line in f if line.strip()]

    # 构建词汇表
    src_vocab.build_vocab(src_sentences, min_freq, max_vocab_size)
    tgt_vocab.build_vocab(tgt_sentences, min_freq, max_vocab_size)

    return src_vocab, tgt_vocab


def get_data_loaders(data_dir: str, batch_size: int = 32, max_length: int = 100,
                     min_freq: int = 2, max_vocab_size: int = 10000):
    """获取数据加载器"""
    train_src = os.path.join(data_dir, 'train.de')
    train_tgt = os.path.join(data_dir, 'train.en')
    valid_src = os.path.join(data_dir, 'valid.de')
    valid_tgt = os.path.join(data_dir, 'valid.en')

    # 构建词汇表
    src_vocab, tgt_vocab = build_vocabularies(train_src, train_tgt, min_freq, max_vocab_size)

    # 创建数据集
    train_dataset = TranslationDataset(train_src, train_tgt, src_vocab.word2idx, tgt_vocab.word2idx, max_length)
    valid_dataset = TranslationDataset(valid_src, valid_tgt, src_vocab.word2idx, tgt_vocab.word2idx, max_length)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader, src_vocab, tgt_vocab