"""
ROCm profiling utilities for kernel analysis.
"""

import torch
from typing import Optional, Dict, Any, List
import time
import logging

logger = logging.getLogger(__name__)


class ROCmProfiler:
    """
    Profiler for ROCm kernel analysis.
    
    Wraps PyTorch profiler with ROCm-specific annotations.
    """
    
    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda:0")
        self.records: List[Dict[str, Any]] = []
    
    def profile_function(self, func, *args, num_warmup: int = 3, num_runs: int = 10, **kwargs):
        """
        Profile a function's execution time and memory usage.
        
        Args:
            func: Function to profile
            num_warmup: Number of warmup iterations
            num_runs: Number of measurement iterations
        
        Returns:
            Dict with timing and memory statistics
        """
        # Warmup
        for _ in range(num_warmup):
            func(*args, **kwargs)
        torch.cuda.synchronize(self.device)
        
        # Profile
        torch.cuda.reset_peak_memory_stats(self.device)
        times = []
        
        for _ in range(num_runs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            torch.cuda.synchronize(self.device)
            times.append(time.perf_counter() - start)
        
        memory = torch.cuda.max_memory_allocated(self.device) / 1e6
        
        import statistics
        
        return {
            "mean_ms": statistics.mean(times) * 1000,
            "std_ms": statistics.stdev(times) * 1000 if len(times) > 1 else 0,
            "min_ms": min(times) * 1000,
            "max_ms": max(times) * 1000,
            "median_ms": statistics.median(times) * 1000,
            "peak_memory_mb": memory,
            "num_runs": num_runs,
        }
    
    def trace(self, output_dir: str = "/tmp/rocm_trace"):
        """
        Context manager for detailed kernel tracing.
        
        Usage:
            with profiler.trace("/tmp/trace"):
                model(input)
        """
        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
