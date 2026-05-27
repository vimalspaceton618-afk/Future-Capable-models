#!/bin/bash
# Preprocess raw WET/WARC -> cleaned text -> tokenized parquet
python src/data/cleaning.py --input /mnt/data/raw/commoncrawl --output /mnt/data/processed/texts.jsonl
python src/data/tokenization.py --data /mnt/data/processed/texts.jsonl --save /mnt/models/tokenizer
python src/data/dataset.py --process