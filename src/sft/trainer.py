"""
Supervised fine-tuning using the HuggingFace Trainer.
"""
import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from data.dataset import SFTDataset
from sft.data_collator import CausalLMCollator
from utils.config_loader import SFTConfig  # similar dataclass for SFT
import logging

logger = logging.getLogger(__name__)

def run_sft(config):
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config.model.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model,
        torch_dtype=torch.bfloat16 if config.model.torch_dtype == "bfloat16" else torch.float32,
        use_flash_attention_2=config.model.use_flash_attention,
    )
    # Ensure pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Datasets
    train_dataset = SFTDataset(config.data.train_file, tokenizer, config.data.max_seq_length)
    eval_dataset = SFTDataset(config.data.validation_file, tokenizer, config.data.max_seq_length)

    # Data collator
    data_collator = CausalLMCollator(tokenizer, max_length=config.data.max_seq_length)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        num_train_epochs=config.training.num_train_epochs,
        warmup_ratio=config.training.warmup_ratio,
        lr_scheduler_type=config.training.lr_scheduler_type,
        bf16=config.training.bf16,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        evaluation_strategy=config.training.evaluation_strategy,
        eval_steps=config.training.eval_steps,
        save_total_limit=config.training.save_total_limit,
        load_best_model_at_end=config.training.load_best_model_at_end,
        metric_for_best_model=config.training.metric_for_best_model,
        deepspeed=config.training.deepspeed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(config.training.output_dir)