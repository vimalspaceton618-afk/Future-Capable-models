"""
Data collator for causal LM that handles variable-length sequences with packing.
"""
import torch
from transformers import DataCollatorForSeq2Seq

class CausalLMCollator:
    def __init__(self, tokenizer, max_length, pad_to_multiple_of=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch):
        # Pad to max length in batch
        input_ids = [torch.tensor(x["input_ids"]) for x in batch]
        labels = [torch.tensor(x["labels"]) for x in batch]
        # Pad
        padded = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        # Pad labels similarly with -100 ignore index
        labels_padded = torch.full_like(padded["input_ids"], -100)
        for i, label in enumerate(labels):
            labels_padded[i, :len(label)] = label
        return {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels": labels_padded,
        }