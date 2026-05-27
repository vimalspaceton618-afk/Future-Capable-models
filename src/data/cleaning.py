"""
Data cleaning pipeline: deduplication, filtering, language detection, and
extraction of high-quality text from WARC/WET files.
"""
import os
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Generator, Optional
import multiprocessing as mp
from functools import partial

import fasttext
import ftfy
import pycld2 as cld2
import simhash
from tqdm import tqdm
import html2text
from warcio.archiveiterator import ArchiveIterator
import gzip

logger = logging.getLogger(__name__)

# Load FastText language identification model (once per process)
LANG_MODEL_PATH = "/mnt/models/lid.176.bin"  # download from FastText
lang_model = None

def init_worker():
    """Initialize worker for multiprocessing: load FastText model."""
    global lang_model
    lang_model = fasttext.load_model(LANG_MODEL_PATH)

class TextCleaner:
    """Cleans raw text: fix encoding, remove boilerplate, filter by language, deduplicate."""
    def __init__(self, min_len: int = 100, max_len: int = 10000, lang: str = "en"):
        self.min_len = min_len
        self.max_len = max_len
        self.target_lang = lang
        self.html_converter = html2text.HTML2Text()
        self.html_converter.ignore_links = True
        self.html_converter.ignore_images = True
        self.html_converter.ignore_emphasis = True
        self.simhasher = simhash.Simhash

    def clean_wet_file(self, file_path: Path) -> List[Dict]:
        """Process a single WET file and return list of cleaned documents."""
        docs = []
        with gzip.open(file_path, "rb") as f:
            for record in ArchiveIterator(f):
                if record.rec_type == "conversion":
                    text = record.content_stream().read().decode("utf-8", errors="replace")
                    cleaned = self.clean_text(text)
                    if cleaned:
                        uri = record.rec_headers.get_header("WARC-Target-URI")
                        doc = {"text": cleaned, "source": uri}
                        docs.append(doc)
        return docs

    def clean_warc_file(self, file_path: Path) -> List[Dict]:
        """Process a WARC file: extract text from HTML responses."""
        docs = []
        with gzip.open(file_path, "rb") as f:
            for record in ArchiveIterator(f):
                if record.rec_type == "response":
                    payload = record.content_stream().read()
                    try:
                        html = payload.decode("utf-8", errors="replace")
                    except:
                        continue
                    # Extract text via html2text
                    text = self.html_converter.handle(html)
                    cleaned = self.clean_text(text)
                    if cleaned:
                        uri = record.rec_headers.get_header("WARC-Target-URI")
                        docs.append({"text": cleaned, "source": uri})
        return docs

    def clean_text(self, text: str) -> Optional[str]:
        """Apply all cleaning steps, return None if text should be discarded."""
        # Fix mojibake
        text = ftfy.fix_text(text)
        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text).strip()
        # Length filter
        if len(text) < self.min_len or len(text) > self.max_len:
            return None
        # Language detection (using CLD2 for speed)
        try:
            is_reliable, _, details = cld2.detect(text)
            if not is_reliable or details[0][1] != self.target_lang:
                return None
        except:
            return None
        # Remove lines with too many special characters (boilerplate)
        lines = text.splitlines()
        kept_lines = []
        for line in lines:
            # Heuristic: if line contains >30% non-alphanumeric, skip
            if len(line) == 0:
                continue
            alpha_ratio = sum(c.isalpha() for c in line) / len(line)
            if alpha_ratio < 0.5:
                continue
            kept_lines.append(line)
        text = "\n".join(kept_lines)
        if len(text) < self.min_len:
            return None
        return text

def deduplicate_documents(docs: List[Dict], threshold: int = 3) -> List[Dict]:
    """
    Near-deduplication using SimHash. Returns deduplicated list.
    """
    seen_hashes = set()
    unique_docs = []
    for doc in docs:
        # Compute SimHash
        hash_val = simhash.Simhash(doc["text"]).value
        # Check distance to existing hashes (hamming distance)
        if not any(simhash.num_differing_bits(hash_val, h) <= threshold for h in seen_hashes):
            seen_hashes.add(hash_val)
            unique_docs.append(doc)
    return unique_docs

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input directory containing raw WARC/WET files")
    parser.add_argument("--output", required=True, help="Output path for cleaned JSONL file")
    args = parser.parse_args()

    # Setup basic logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    cleaner = TextCleaner()
    input_dir = Path(args.input)
    if not input_dir.exists():
        logger.error(f"Input directory {input_dir} does not exist.")
        sys_exit = True
    else:
        sys_exit = False

    if not sys_exit:
        # Find all wet or warc files
        files = list(input_dir.glob("*.wet.gz")) + list(input_dir.glob("*.warc.gz"))
        if not files:
            # Check for uncompressed or non-gz files as fallback
            files = [f for f in input_dir.glob("*") if f.is_file()]

        logger.info(f"Found {len(files)} files to clean.")

        all_docs = []
        for f in files:
            logger.info(f"Processing file: {f.name}")
            if "wet" in f.name:
                docs = cleaner.clean_wet_file(f)
            elif "warc" in f.name:
                docs = cleaner.clean_warc_file(f)
            else:
                # Try wet as default
                try:
                    docs = cleaner.clean_wet_file(f)
                except Exception:
                    try:
                        docs = cleaner.clean_warc_file(f)
                    except Exception:
                        logger.warning(f"Could not parse file {f.name}")
                        continue
            all_docs.extend(docs)

        # Deduplicate
        logger.info(f"Cleaned {len(all_docs)} raw documents. Deduplicating...")
        unique_docs = deduplicate_documents(all_docs)
        logger.info(f"Deduplicated down to {len(unique_docs)} documents.")

        # Save to JSONL
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as out_f:
            for doc in unique_docs:
                out_f.write(json.dumps(doc) + "\n")
        logger.info(f"Saved cleaned and deduplicated documents to {args.output}")