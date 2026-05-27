import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
from datasets import load_dataset
from rlhf.reward_model import train_reward_model
from rlhf.ppo_trainer import run_ppo
from rlhf.constitutional_ai import ConstitutionalAI
from utils.config_loader import RLHFConfig  # unified config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=["reward", "ppo", "constitutional"], required=True)
    args = parser.parse_args()
    config = RLHFConfig.from_yaml(args.config)

    if args.stage == "reward":
        train_reward_model(config.reward)
    elif args.stage == "ppo":
        run_ppo(config.ppo)
    elif args.stage == "constitutional":
        cai = ConstitutionalAI(config.ppo.sft_model_path, config.ppo.reward_model_path, config.constitutional.principles)
        prompts = load_dataset("json", data_files=config.constitutional.critique_dataset, split="train")["prompt"]
        improved = cai.run_critique_revision_loop(prompts, num_iterations=1)
        # Save improved data for further SFT
        with open("/mnt/data/rlhf/improved_responses.jsonl", "w") as f:
            for item in improved:
                f.write(json.dumps(item) + "\n")