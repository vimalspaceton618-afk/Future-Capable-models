"""
Custom training loop using DeepSpeed and PyTorch FSDP integration.
We'll leverage HuggingFace Trainer with DeepSpeed plugin for simplicity.
"""
import os
import math
import torch
from torch.utils.data import DataLoader
from transformers import (
    Trainer,
    TrainingArguments,
    HfArgumentParser,
    set_seed,
    EarlyStoppingCallback,
)
from transformers.integrations import DeepSpeedPlugin
from utils.config_loader import PretrainConfig
from utils.distributed import init_distributed, cleanup_distributed
from pretraining.model import create_pretrain_model
from data.dataset import PretrainDataset
import logging

logger = logging.getLogger(__name__)

def train_pretrain(config: PretrainConfig):
    """Main pre-training function."""
    # Distributed setup
    local_rank, world_size, rank = init_distributed(config)
    set_seed(config.training.seed)

    # Tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.data.tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token

    # Dataset
    train_dataset = PretrainDataset(
        data_dir=os.path.join(config.data.processed_dir, "train"),
        tokenizer=tokenizer,
        seq_length=config.data.sequence_length,
        world_size=world_size,
        rank=rank,
    )

    # Model
    model = create_pretrain_model(config)
    # Enable gradient checkpointing
    if config.distributed.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_steps=config.training.warmup_steps,
        max_steps=config.training.max_steps,
        lr_scheduler_type=config.training.lr_scheduler_type,
        adam_beta1=config.training.adam_beta1,
        adam_beta2=config.training.adam_beta2,
        adam_epsilon=config.training.adam_epsilon,
        max_grad_norm=config.training.max_grad_norm,
        logging_dir=config.logging.logging_dir,
        report_to=config.logging.report_to,
        logging_steps=config.logging.log_interval,
        save_steps=config.logging.save_interval,
        save_total_limit=config.logging.save_total_limit,
        fp16=config.distributed.fp16,
        bf16=config.distributed.bf16,
        deepspeed=config.distributed.deepspeed_config,
        seed=config.training.seed,
        dataloader_num_workers=4,
        gradient_checkpointing=config.distributed.gradient_checkpointing,
        # For iterable dataset we need to set max_steps directly; no epoch
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # Start training
    trainer.train(resume_from_checkpoint=True)
    trainer.save_model()
    tokenizer.save_pretrained(config.training.output_dir)
    cleanup_distributed()