"""
ROCm-Infer: Multi-Modal Inference Engine for AMD GPUs

High-performance inference engine optimized for AMD Instinct & Radeon GPUs
via ROCm. Supports LLM, Vision, and Audio models with native HIP acceleration.
"""

__version__ = "0.1.0"
__author__ = "Kevin Royale"

from .engine import InferenceEngine
from .models.base import BaseModel

__all__ = ["InferenceEngine", "BaseModel"]
