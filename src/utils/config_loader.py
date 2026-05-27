"""
Unified configuration loader using dataclasses and YAML.
"""
import yaml
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

@dataclass
class DataConfig:
    raw_dir: str = "/mnt/data/raw/commoncrawl"
    processed_dir: str = "/mnt/data/processed"
    tokenizer_path: str = "/mnt/models/tokenizer"
    sequence_length: int = 2048
    max_samples: Optional[int] = None
    num_proc: int = 64

@dataclass
class ModelConfig:
    vocab_size: int = 50304
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    intermediate_size: int = 11008
    max_position_embeddings: int = 2048
    type_vocab_size: int = 1
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-5
    use_cache: bool = False
    tie_word_embeddings: bool = False
    rope_scaling: Optional[Dict] = None

@dataclass
class TrainingConfig:
    output_dir: str = "/mnt/models/pretrain"
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 64
    global_batch_size: int = 512
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    max_steps: int = 300000
    lr_scheduler_type: str = "cosine"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    seed: int = 42

@dataclass
class DistributedConfig:
    backend: str = "nccl"
    find_unused_parameters: bool = False
    deepspeed_config: str = "ds_config_zero3.json"
    master_addr: str = "localhost"
    master_port: str = "12355"
    world_size: int = 8
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False

@dataclass
class LoggingConfig:
    logging_dir: str = "/mnt/logs/pretrain"
    report_to: str = "wandb"
    log_interval: int = 50
    save_interval: int = 5000
    eval_interval: int = 5000
    save_total_limit: int = 5

@dataclass
class PretrainConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "PretrainConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(
            data=DataConfig(**data.get("data", {})),
            model=ModelConfig(**data.get("model", {})),
            training=TrainingConfig(**data.get("training", {})),
            distributed=DistributedConfig(**data.get("distributed", {})),
            logging=LoggingConfig(**data.get("logging", {})),
        )

# ------------------------------------------------------------
# Supervised Fine-Tuning (SFT) Configurations
# ------------------------------------------------------------

@dataclass
class SFTDataConfig:
    train_file: str = "/mnt/data/sft/train.jsonl"
    validation_file: str = "/mnt/data/sft/valid.jsonl"
    max_seq_length: int = 2048

@dataclass
class SFTModelConfig:
    base_model: str = "/mnt/models/pretrain"
    use_flash_attention: bool = True
    torch_dtype: str = "bfloat16"

@dataclass
class SFTTrainingConfig:
    output_dir: str = "/mnt/models/sft"
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2.0e-5
    num_train_epochs: int = 3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    evaluation_strategy: str = "steps"
    eval_steps: int = 500
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    deepspeed: Optional[str] = "ds_config_zero2.json"

@dataclass
class SFTConfig:
    data: SFTDataConfig = field(default_factory=SFTDataConfig)
    model: SFTModelConfig = field(default_factory=SFTModelConfig)
    training: SFTTrainingConfig = field(default_factory=SFTTrainingConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "SFTConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(
            data=SFTDataConfig(**data.get("data", {})),
            model=SFTModelConfig(**data.get("model", {})),
            training=SFTTrainingConfig(**data.get("training", {})),
        )

# ------------------------------------------------------------
# RLHF & Constitutional AI Configurations
# ------------------------------------------------------------

@dataclass
class RewardConfig:
    data_path: str = "/mnt/data/rlhf/comparisons.jsonl"
    base_model: str = "/mnt/models/sft"
    output_dir: str = "/mnt/models/reward"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 32
    learning_rate: float = 1.0e-5
    num_train_epochs: int = 2
    max_seq_length: int = 2048
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 200
    deepspeed: Optional[str] = "ds_config_zero2.json"

@dataclass
class PPOConfig:
    sft_model_path: str = "/mnt/models/sft"
    reward_model_path: str = "/mnt/models/reward"
    output_dir: str = "/mnt/models/rlhf"
    dataset_path: str = "/mnt/data/rlhf/prompts.jsonl"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 1.41e-5
    num_train_epochs: int = 1
    max_seq_length: int = 1024
    response_length: int = 256
    temperature: float = 0.7
    top_p: float = 1.0
    kl_penalty: str = "kl"
    kl_coef: float = 0.2
    cliprange: float = 0.2
    vf_coef: float = 0.1
    lam: float = 0.95
    gamma: float = 1.0
    target_kl: float = 6.0
    ppo_epochs: int = 4
    mini_batch_size: int = 2
    early_stopping: bool = False
    bf16: bool = True
    deepspeed: Optional[str] = "ds_config_zero3.json"

@dataclass
class ConstitutionalConfig:
    principles: List[str] = field(default_factory=list)
    critique_dataset: str = "/mnt/data/rlhf/critique_prompts.jsonl"
    num_critique_steps: int = 500

@dataclass
class RLHFConfig:
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    constitutional: ConstitutionalConfig = field(default_factory=ConstitutionalConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "RLHFConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(
            reward=RewardConfig(**data.get("reward", {})),
            ppo=PPOConfig(**data.get("ppo", {})),
            constitutional=ConstitutionalConfig(**data.get("constitutional", {})),
        )