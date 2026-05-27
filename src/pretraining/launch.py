"""
Entry point for pre-training with SLURM or torchrun.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from utils.config_loader import PretrainConfig
from utils.logging_utils import setup_logging
from pretraining.trainer import train_pretrain

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to pretrain config YAML")
    args = parser.parse_args()

    config = PretrainConfig.from_yaml(args.config)
    setup_logging(config.logging.logging_dir)

    # Set environment for distributed
    os.environ["MASTER_ADDR"] = config.distributed.master_addr
    os.environ["MASTER_PORT"] = str(config.distributed.master_port)

    train_pretrain(config)

if __name__ == "__main__":
    main()