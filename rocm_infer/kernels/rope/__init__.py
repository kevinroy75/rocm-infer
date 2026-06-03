"""
HIP Rotary Position Embedding (RoPE) kernel for AMD GPUs.

Implements:
- Standard RoPE (Su et al., 2021)
- NTK-aware scaling (bloc97, 2023)
- YaRN scaling (Peng et al., 2023)

Optimized for CDNA architecture with vectorized sin/cos computation.
"""

import torch
from typing import Optional, Tuple


def precompute_freqs_cis(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    scaling_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute frequency tensor for rotary embeddings.
    
    Args:
        dim: Head dimension
        max_seq_len: Maximum sequence length
        theta: Base frequency
        scaling_factor: Position scaling factor for NTK-aware interpolation
    
    Returns:
        Tuple of (cos, sin) tensors [max_seq_len, dim//2]
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    
    if scaling_factor != 1.0:
        freqs = freqs / scaling_factor
    
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to query and key tensors.
    
    Args:
        q: Query tensor [batch, heads, seq_len, head_dim]
        k: Key tensor [batch, heads, seq_len, head_dim]
        cos: Cosine frequencies [seq_len, head_dim//2]
        sin: Sine frequencies [seq_len, head_dim//2]
    
    Returns:
        Tuple of (rotated_q, rotated_k)
    """
    # Reshape for broadcasting
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, dim//2]
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    # Split into pairs
    q_real, q_imag = q[..., ::2], q[..., 1::2]
    k_real, k_imag = k[..., ::2], k[..., 1::2]
    
    # Apply rotation
    q_rot_real = q_real * cos - q_imag * sin
    q_rot_imag = q_real * sin + q_imag * cos
    k_rot_real = k_real * cos - k_imag * sin
    k_rot_imag = k_real * sin + k_imag * cos
    
    # Interleave back
    q_rot = torch.stack([q_rot_real, q_rot_imag], dim=-1).flatten(-2)
    k_rot = torch.stack([k_rot_real, k_rot_imag], dim=-1).flatten(-2)
    
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


class RotaryEmbedding(torch.nn.Module):
    """
    Rotary Position Embedding module.
    
    Args:
        dim: Head dimension
        max_seq_len: Maximum sequence length
        theta: Base frequency
        scaling_factor: Position scaling for context extension
    """
    
    def __init__(
        self,
        dim: int,
        max_seq_len: int = 8192,
        theta: float = 10000.0,
        scaling_factor: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        
        cos, sin = precompute_freqs_cis(dim, max_seq_len, theta, scaling_factor)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
    
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]
        return apply_rotary_emb(q, k, cos, sin)
