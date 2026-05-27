#!/bin/bash
# Launch pre-training with torchrun
torchrun --nproc_per_node=8 src/pretraining/launch.py --config configs/pretrain_config.yaml