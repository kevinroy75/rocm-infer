"""
Distributed tensor parallelism via RCCL for multi-GPU inference.
"""

import torch
import torch.distributed as dist
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def init_distributed(backend: str = "nccl"):
    """
    Initialize distributed process group.
    
    Note: On ROCm, 'nccl' backend maps to RCCL automatically.
    """
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
        logger.info(f"Distributed initialized: rank {dist.get_rank()}/{dist.get_world_size()}")


def tensor_parallel_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    gather_output: bool = True,
) -> torch.Tensor:
    """
    Column-parallel linear layer for tensor parallelism.
    
    Args:
        x: Input tensor [batch, seq_len, hidden_dim]
        weight: Partitioned weight [hidden_dim/partition, hidden_dim]
        bias: Optional bias
        gather_output: Whether to all-gather outputs
    
    Returns:
        Output tensor (gathered or partitioned)
    """
    output = torch.nn.functional.linear(x, weight, bias)
    
    if gather_output and dist.is_initialized():
        output = all_gather_tensor(output)
    
    return output


def all_gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """All-gather across tensor parallel ranks."""
    world_size = dist.get_world_size()
    if world_size == 1:
        return tensor
    
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return torch.cat(gathered, dim=-1)


def reduce_scatter_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter across tensor parallel ranks."""
    world_size = dist.get_world_size()
    if world_size == 1:
        return tensor
    
    output = torch.empty_like(tensor)
    dist.reduce_scatter(output, tensor)
    return output
