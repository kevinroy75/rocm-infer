"""
GPU memory management utilities for ROCm.
"""

import torch
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)


def get_gpu_memory_info(device: Optional[torch.device] = None) -> Dict[str, float]:
    """
    Get GPU memory information.
    
    Returns dict with:
    - total_mb: Total GPU memory
    - used_mb: Currently allocated memory
    - free_mb: Available memory
    - peak_mb: Peak allocated memory
    """
    if device is None:
        device = torch.device("cuda:0")
    
    props = torch.cuda.get_device_properties(device)
    total = props.total_mem / 1e6
    allocated = torch.cuda.memory_allocated(device) / 1e6
    reserved = torch.cuda.memory_reserved(device) / 1e6
    peak = torch.cuda.max_memory_allocated(device) / 1e6
    
    return {
        "total_mb": total,
        "used_mb": allocated,
        "reserved_mb": reserved,
        "free_mb": total - reserved,
        "peak_mb": peak,
        "utilization_pct": (allocated / total) * 100,
    }


class MemoryPool:
    """
    Custom memory pool for reduced fragmentation on AMD GPUs.
    
    Uses PyTorch's expandable_segments when available (ROCm 6.0+).
    """
    
    def __init__(self, device: Optional[torch.device] = None, fraction: float = 0.90):
        self.device = device or torch.device("cuda:0")
        self.fraction = fraction
        
        # Set memory fraction
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
        
        # Enable expandable segments for reduced fragmentation
        try:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
            logger.info("Memory pool: expandable_segments enabled")
        except Exception:
            logger.debug("expandable_segments not available")
    
    def info(self) -> Dict[str, float]:
        return get_gpu_memory_info(self.device)
    
    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats(self.device)
    
    def empty_cache(self):
        torch.cuda.empty_cache()
