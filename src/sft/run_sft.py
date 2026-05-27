import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from sft.trainer import run_sft
from utils.config_loader import SFTConfig
from utils.logging_utils import setup_logging

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = SFTConfig.from_yaml(args.config)
    setup_logging(config.training.output_dir)
    run_sft(config)