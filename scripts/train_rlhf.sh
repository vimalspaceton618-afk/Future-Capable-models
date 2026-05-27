#!/bin/bash
# Train reward model
deepspeed --num_gpus 8 src/rlhf/run_rlhf.py --config configs/rlhf_config.yaml --stage reward
# PPO
accelerate launch src/rlhf/run_rlhf.py --config configs/rlhf_config.yaml --stage ppo
# Constitutional AI (optional)
python src/rlhf/run_rlhf.py --config configs/rlhf_config.yaml --stage constitutional