"""
Create efficient PyTorch datasets for pre-training (causal LM) and SFT.
"""
import os
import json
import logging
from typing import List, Optional, Dict
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
from datasets import load_dataset, Dataset as HFDataset
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

class PretrainDataset(IterableDataset):
    """
    Iterable dataset that streams tokenized text from preprocessed Parquet files.
    We use HuggingFace datasets for sharding and streaming.
    """
    def __init__(self, data_dir: str, tokenizer: PreTrainedTokenizerBase, seq_length: int, world_size: int, rank: int):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.world_size = world_size
        self.rank = rank

        # Load dataset in streaming mode, sharded by worker
        self.dataset = load_dataset(
            "parquet",
            data_files=f"{data_dir}/*.parquet",
            split="train",
            streaming=True,
        ).shuffle(buffer_size=10000, seed=42)

        # We'll take the 'text' column
        self.dataset = self.dataset.map(self._tokenize, remove_columns=["text"], batched=False)

    def _tokenize(self, example):
        # Tokenize to list of token IDs
        encoding = self.tokenizer(example["text"], truncation=False, return_attention_mask=False)
        return {"input_ids": encoding["input_ids"]}

    def __iter__(self):
        # We need to iterate and buffer tokens to create fixed-length sequences
        buffer = []
        for sample in self.dataset:
            # sample is a dict with 'input_ids'
            token_ids = sample["input_ids"]
            buffer.extend(token_ids)
            while len(buffer) >= self.seq_length:
                seq = buffer[:self.seq_length]
                buffer = buffer[self.seq_length:]
                yield {
                    "input_ids": torch.tensor(seq, dtype=torch.long),
                    "labels": torch.tensor(seq, dtype=torch.long),  # shift inside model
                    "attention_mask": torch.ones(self.seq_length, dtype=torch.long),
                }

class SFTDataset(Dataset):
    """Map-style dataset for supervised fine-tuning."""
    def __init__(self, data_file: str, tokenizer: PreTrainedTokenizerBase, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        with open(data_file, "r") as f:
            for line in f:
                self.examples.append(json.loads(line))
        logger.info(f"Loaded {len(self.examples)} SFT examples.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        instruction = example.get("instruction", "")
        output = example.get("output", "")
        # Format as prompt
        text = f"<s>Instruction: {instruction}\n\nResponse: {output}</s>"
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        input_ids = encoding["input_ids"]
        labels = input_ids.copy()  # causal LM
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1]*len(input_ids),
        }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--process", action="store_true", help="Process texts.jsonl into Parquet files")
    parser.add_argument("--config", default="configs/pretrain_config.yaml", help="Path to config file")
    args = parser.parse_args()

    if args.process:
        # Resolve imports dynamically at runtime
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from utils.config_loader import PretrainConfig

        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

        try:
            config = PretrainConfig.from_yaml(args.config)
            processed_dir = config.data.processed_dir
            tokenizer_path = config.data.tokenizer_path
        except Exception as e:
            logger.warning(f"Could not load config: {e}. Using default values.")
            processed_dir = "/mnt/data/processed"
            tokenizer_path = "/mnt/models/tokenizer"

        input_jsonl = os.path.join(processed_dir, "texts.jsonl")
        output_dir = os.path.join(processed_dir, "train")
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"Processing {input_jsonl} into Parquet shards in {output_dir}")

        if os.path.exists(input_jsonl):
            # Load dataset from JSONL
            hf_dataset = HFDataset.from_json(input_jsonl)
            # Save to Parquet shards
            num_shards = 10
            logger.info(f"Writing {num_shards} parquet shards...")
            for i in range(num_shards):
                shard = hf_dataset.shard(num_shards=num_shards, index=i)
                shard_path = os.path.join(output_dir, f"shard_{i:04d}.parquet")
                shard.to_parquet(shard_path)
            logger.info("Dataset processing and Parquet sharding complete.")
        else:
            logger.error(f"Input JSONL file not found at: {input_jsonl}")