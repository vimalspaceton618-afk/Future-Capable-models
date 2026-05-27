"""
Distributed training utilities.
"""
import os
import torch
import torch.distributed as dist
import logging

logger = logging.getLogger(__name__)

def init_distributed(config):
    """Initialize the distributed environment."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = 0
        world_size = config.distributed.world_size
        local_rank = 0
        os.environ["MASTER_ADDR"] = config.distributed.master_addr
        os.environ["MASTER_PORT"] = str(config.distributed.master_port)

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend=config.distributed.backend,
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )
    dist.barrier()
    logger.info(f"Distributed initialized: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    return local_rank, world_size, rank

def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process():
    return (not dist.is_initialized()) or (dist.get_rank() == 0)

def print_on_main(msg):
    if is_main_process():
        logger.info(msg)