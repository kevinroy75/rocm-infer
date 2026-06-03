"""
Tests for ROCm-Infer kernel implementations.
"""

import pytest
import torch
import numpy as np


def has_rocm():
    """Check if ROCm is available."""
    return hasattr(torch.version, "hip") and torch.version.hip is not None


def has_gpu():
    """Check if any GPU is available."""
    return torch.cuda.is_available()


@pytest.fixture
def device():
    if has_gpu():
        return torch.device("cuda:0")
    pytest.skip("No GPU available")


@pytest.fixture
def dtype():
    return torch.float16


class TestRMSNorm:
    """Tests for RMSNorm kernel."""
    
    def test_rmsnorm_forward(self, device, dtype):
        """Test RMSNorm forward pass."""
        from rocm_infer.kernels.rmsnorm import rms_norm
        
        batch_size, seq_len, hidden_dim = 2, 128, 4096
        x = torch.randn(batch_size, seq_len, hidden_dim, device=device, dtype=dtype)
        weight = torch.ones(hidden_dim, device=device, dtype=dtype)
        
        output = rms_norm(x, weight, eps=1e-6)
        
        assert output.shape == x.shape
        assert output.dtype == dtype
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_rmsnorm_numerical_stability(self, device, dtype):
        """Test RMSNorm with extreme values."""
        from rocm_infer.kernels.rmsnorm import rms_norm
        
        x = torch.ones(1, 1, 1024, device=device, dtype=dtype) * 1e6
        weight = torch.ones(1024, device=device, dtype=dtype)
        
        output = rms_norm(x, weight, eps=1e-6)
        assert not torch.isnan(output).any()


class TestRotaryEmbedding:
    """Tests for Rotary Position Embedding kernel."""
    
    def test_rope_apply(self, device, dtype):
        """Test RoPE application."""
        from rocm_infer.kernels.rope import apply_rotary_emb
        
        batch, heads, seq_len, head_dim = 2, 32, 256, 128
        q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        
        cos = torch.cos(torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1).repeat(1, head_dim // 2))
        sin = torch.sin(torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1).repeat(1, head_dim // 2))
        
        q_rot, k_rot = apply_rotary_emb(q, k, cos, sin)
        
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
        assert not torch.isnan(q_rot).any()


class TestFlashAttention:
    """Tests for FlashAttention HIP kernel."""
    
    @pytest.mark.skipif(not has_gpu(), reason="No GPU available")
    def test_flash_attn_forward(self, device, dtype):
        """Test FlashAttention forward pass."""
        from rocm_infer.kernels.flash_attn import flash_attention
        
        batch, heads, seq_len, head_dim = 2, 32, 512, 128
        q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        
        output = flash_attention(q, k, v)
        
        assert output.shape == q.shape
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    @pytest.mark.skipif(not has_gpu(), reason="No GPU available")
    def test_flash_attn_matches_pytorch(self, device, dtype):
        """Test FlashAttention matches PyTorch reference implementation."""
        from rocm_infer.kernels.flash_attn import flash_attention
        
        batch, heads, seq_len, head_dim = 1, 8, 256, 64
        q = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
        
        # Reference: PyTorch scaled dot-product attention
        ref_output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        
        # Our implementation
        custom_output = flash_attention(q, k, v)
        
        # Check similarity (allow small numerical differences)
        assert torch.allclose(custom_output, ref_output, atol=1e-2, rtol=1e-2)


class TestKVCache:
    """Tests for PagedAttention KV cache."""
    
    def test_kv_cache_allocation(self, device, dtype):
        """Test KV cache page allocation."""
        from rocm_infer.models.base import KVCache
        
        cache = KVCache(
            num_layers=32,
            num_heads=32,
            head_dim=128,
            max_seq_len=4096,
            page_size=16,
            dtype=dtype,
            device=device,
        )
        
        # Allocate pages
        pages = cache.allocate(100)
        assert len(pages) > 0
        
        # Free pages
        cache.free(pages)
        assert len(cache.free_pages) == cache.num_pages
    
    def test_kv_cache_exhaustion(self, device, dtype):
        """Test KV cache memory exhaustion."""
        from rocm_infer.models.base import KVCache
        
        cache = KVCache(
            num_layers=32,
            num_heads=32,
            head_dim=128,
            max_seq_len=256,  # Small cache
            page_size=16,
            dtype=dtype,
            device=device,
        )
        
        # Try to allocate more than available
        with pytest.raises(RuntimeError, match="KV cache exhausted"):
            cache.allocate(10000)
