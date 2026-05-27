"""
Train a reward model from human preference comparisons.
Uses a base SFT model with a value head (linear layer).
"""
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
from dataclasses import dataclass
from typing import Dict
import logging

logger = logging.getLogger(__name__)

@dataclass
class RewardDataCollator:
    tokenizer: AutoTokenizer
    max_length: int

    def __call__(self, batch):
        # Batch contains chosen and rejected strings
        chosen = [item["chosen"] for item in batch]
        rejected = [item["rejected"] for item in batch]
        # Tokenize both
        chosen_enc = self.tokenizer(chosen, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        rejected_enc = self.tokenizer(rejected, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        return {
            "input_ids_chosen": chosen_enc["input_ids"],
            "attention_mask_chosen": chosen_enc["attention_mask"],
            "input_ids_rejected": rejected_enc["input_ids"],
            "attention_mask_rejected": rejected_enc["attention_mask"],
        }

class RewardModel(nn.Module):
    def __init__(self, base_model_name: str, torch_dtype=torch.bfloat16):
        super().__init__()
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            output_hidden_states=True,
        )
        # Use the last hidden state of the last token for reward
        config = self.base_model.config
        self.value_head = nn.Linear(config.hidden_size, 1, bias=False)
        # Initialize value head
        nn.init.normal_(self.value_head.weight, std=1 / (config.hidden_size ** 0.5))

    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1]  # (batch, seq, hidden)
        # Get last token's hidden state (account for padding)
        sequence_lengths = attention_mask.sum(dim=1) - 1  # index of last non-pad token
        batch_size = last_hidden.shape[0]
        reward_hidden = last_hidden[torch.arange(batch_size, device=last_hidden.device), sequence_lengths]
        reward = self.value_head(reward_hidden).squeeze(-1)  # (batch,)
        return reward

def train_reward_model(config_reward):
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config_reward.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    dataset = load_dataset("json", data_files=config_reward.data_path, split="train")
    # Split train/eval
    dataset = dataset.train_test_split(test_size=0.05)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]

    # Model
    model = RewardModel(config_reward.base_model)

    # Data collator
    collator = RewardDataCollator(tokenizer, config_reward.max_seq_length)

    # Custom trainer for reward modeling (pairwise loss)
    class RewardTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            # chosen
            reward_chosen = model(
                input_ids=inputs["input_ids_chosen"],
                attention_mask=inputs["attention_mask_chosen"],
            )
            reward_rejected = model(
                input_ids=inputs["input_ids_rejected"],
                attention_mask=inputs["attention_mask_rejected"],
            )
            loss = -torch.nn.functional.logsigmoid(reward_chosen - reward_rejected).mean()
            return (loss, {"loss": loss}) if return_outputs else loss

    training_args = TrainingArguments(
        output_dir=config_reward.output_dir,
        per_device_train_batch_size=config_reward.per_device_train_batch_size,
        gradient_accumulation_steps=config_reward.gradient_accumulation_steps,
        learning_rate=config_reward.learning_rate,
        num_train_epochs=config_reward.num_train_epochs,
        bf16=config_reward.bf16,
        logging_steps=config_reward.logging_steps,
        save_steps=config_reward.save_steps,
        evaluation_strategy="steps",
        eval_steps=config_reward.save_steps,
        deepspeed=config_reward.deepspeed,
        remove_unused_columns=False,
    )

    trainer = RewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model()