#!/bin/bash
deepspeed --num_gpus 8 src/sft/run_sft.py --config configs/sft_config.yaml