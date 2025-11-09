import yaml
import os
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class DataConfig:
    data_dir: str = "data/iwslt2017"
    src_lang: str = "en"
    tgt_lang: str = "de"
    max_length: int = 100
    vocab_size: int = 10000


@dataclass
class ModelConfig:
    d_model: int = 128
    nhead: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 512
    dropout: float = 0.1
    activation: str = "relu"


@dataclass
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 3e-4
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-9
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    warmup_steps: int = 4000
    label_smoothing: float = 0.1


@dataclass
class ExperimentConfig:
    seed: int = 42
    log_interval: int = 100
    save_interval: int = 5
    eval_interval: int = 1
    output_dir: str = "results"


class Config:
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.experiment = ExperimentConfig()

    @classmethod
    def from_yaml(cls, filepath: str):
        """从YAML文件加载配置（可选）"""
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
            return cls.from_dict(config_dict)
        else:
            print(f"配置文件 {filepath} 不存在，使用默认配置")
            return cls()

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]):
        """从字典创建配置"""
        instance = cls()
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                setattr(instance.data, key, value)
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                setattr(instance.model, key, value)
        if 'training' in config_dict:
            for key, value in config_dict['training'].items():
                setattr(instance.training, key, value)
        if 'experiment' in config_dict:
            for key, value in config_dict['experiment'].items():
                setattr(instance.experiment, key, value)
        return instance


def get_config():
    """获取配置，优先从YAML文件，如果不存在则使用默认值"""
    config_path = "configs/base.yaml"
    return Config.from_yaml(config_path)