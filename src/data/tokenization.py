"""
Train a BPE tokenizer (using HuggingFace Tokenizers) and save it.
"""
import os
import json
from pathlib import Path
from typing import List
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from transformers import PreTrainedTokenizerFast

def train_tokenizer(
    data_files: List[str],
    save_dir: str,
    vocab_size: int = 50304,
    min_frequency: int = 2,
    special_tokens: List[str] = ["<s>", "</s>", "<pad>", "<unk>", "<mask>"],
):
    """Train a BPE tokenizer and save as HuggingFace compatible."""
    # Initialize tokenizer
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)

    # Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # Train
    tokenizer.train(files=data_files, trainer=trainer)

    # Save
    os.makedirs(save_dir, exist_ok=True)
    tokenizer.save(os.path.join(save_dir, "tokenizer.json"))

    # Convert to HF format
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>",
    )
    hf_tokenizer.save_pretrained(save_dir)
    print(f"Tokenizer saved to {save_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to cleaned JSONL file")
    parser.add_argument("--save", required=True, help="Directory to save the tokenizer")
    args = parser.parse_args()

    # Train tokenizer expects a list of plain text files.
    # Since our output is a JSONL file containing {"text": "...", "source": "..."},
    # BpeTrainer would learn on JSON formatting characters if we train on the JSONL raw file.
    # To train properly, we extract raw texts to a temporary plain text file and train on it.
    temp_text_file = args.data + ".raw_txt"
    print(f"Extracting raw texts from {args.data} for tokenizer training...")
    with open(args.data, "r", encoding="utf-8") as f, open(temp_text_file, "w", encoding="utf-8") as out:
        for line in f:
            try:
                doc = json.loads(line)
                text = doc.get("text", "")
                if text:
                    out.write(text + "\n")
            except Exception:
                pass

    print(f"Training tokenizer on {temp_text_file}...")
    train_tokenizer([temp_text_file], args.save)

    # Cleanup temporary file
    try:
        os.remove(temp_text_file)
    except Exception:
        pass