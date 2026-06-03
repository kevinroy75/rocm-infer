"""
Core inference engine with ROCm-optimized pipeline.
"""

import torch
import logging
from typing import Optional, Dict, Any, List, Union
from pathlib import Path

logger = logging.getLogger(__name__)


class InferenceEngine:
    """
    Main inference engine for multi-modal models on AMD GPUs.
    
    Handles model loading, memory management, and inference orchestration
    with ROCm-specific optimizations.
    
    Args:
        device: Target HIP device (e.g., "hip:0", "hip:0,1" for multi-GPU)
        dtype: Computation dtype (float16, bfloat16, float32)
        max_memory: Maximum GPU memory fraction to use (0.0-1.0)
        enable_tunableop: Enable PyTorch TunableOp for GEMM optimization
    """
    
    SUPPORTED_DEVICES = ["hip", "cuda"]  # cuda as fallback for portability
    
    def __init__(
        self,
        device: str = "hip:0",
        dtype: torch.dtype = torch.float16,
        max_memory: float = 0.90,
        enable_tunableop: bool = True,
    ):
        self.device = self._resolve_device(device)
        self.dtype = dtype
        self.max_memory = max_memory
        self.model = None
        self.tokenizer = None
        
        # ROCm-specific setup
        if self._is_rocm_available():
            self._setup_rocm_optimizations(enable_tunableop)
        else:
            logger.warning("ROCm not detected. Running in compatibility mode.")
    
    def _resolve_device(self, device: str) -> torch.device:
        """Resolve device string to torch.device with ROCm awareness."""
        if device.startswith("hip"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "HIP device requested but no AMD GPU found. "
                    "Ensure ROCm is installed and /dev/kfd is accessible."
                )
            return torch.device(device)
        elif device.startswith("cuda"):
            return torch.device(device)
        else:
            raise ValueError(f"Unsupported device: {device}. Use 'hip:N' or 'cuda:N'.")
    
    def _is_rocm_available(self) -> bool:
        """Check if running on ROCm backend."""
        return hasattr(torch.version, "hip") and torch.version.hip is not None
    
    def _setup_rocm_optimizations(self, enable_tunableop: bool):
        """Configure ROCm-specific optimizations."""
        logger.info(f"ROCm {torch.version.hip} detected")
        
        # Enable TunableOp for auto-selecting optimal GEMM algorithms
        if enable_tunableop:
            try:
                torch._C._linalg._lu_tunableop_enable(True)
                logger.info("TunableOp enabled for GEMM optimization")
            except Exception:
                logger.debug("TunableOp not available in this PyTorch build")
        
        # Set memory management strategy
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(self.max_memory)
        
        # Enable memory pool for reduced fragmentation
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        
        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)} | "
            f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB | "
            f"Arch: {self._get_gpu_arch()}"
        )
    
    def _get_gpu_arch(self) -> str:
        """Detect AMD GPU architecture."""
        props = torch.cuda.get_device_properties(0)
        name = props.name.lower()
        
        if "mi300" in name:
            return "gfx942 (CDNA3)"
        elif "mi250" in name:
            return "gfx90a (CDNA2)"
        elif "mi210" in name:
            return "gfx90a (CDNA2)"
        elif "mi100" in name:
            return "gfx908 (CDNA1)"
        elif "7900" in name or "navi3" in name:
            return "gfx1100 (RDNA3)"
        else:
            return f"unknown ({name})"
    
    def load_model(
        self,
        model_path: str,
        model_type: str = "auto",
        quantization: Optional[str] = None,
        tensor_parallel: int = 1,
        **kwargs,
    ):
        """
        Load a model with ROCm optimizations.
        
        Args:
            model_path: HuggingFace model ID or local path
            model_type: Model type ("llm", "vision", "audio", "auto")
            quantization: Quantization method ("fp8", "int4", None)
            tensor_parallel: Number of GPUs for tensor parallelism
            **kwargs: Additional model-specific arguments
        """
        from .models import load_model as _load_model
        
        logger.info(f"Loading model: {model_path}")
        logger.info(f"  Type: {model_type} | Quantization: {quantization} | TP: {tensor_parallel}")
        
        self.model = _load_model(
            model_path=model_path,
            model_type=model_type,
            device=self.device,
            dtype=self.dtype,
            quantization=quantization,
            tensor_parallel=tensor_parallel,
            **kwargs,
        )
        
        logger.info(f"Model loaded successfully. Parameters: {self.model.num_parameters / 1e9:.2f}B")
        return self.model
    
    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        stream: bool = False,
        **kwargs,
    ) -> Union[str, List[str]]:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 = greedy)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Repetition penalty factor
            stream: Whether to stream tokens
            
        Returns:
            Generated text string (or list if batch)
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate with ROCm-optimized path
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=temperature > 0,
            **kwargs,
        )
        
        # Decode
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True,
        )
        
        return generated
    
    def profile(self, prompt: str, num_tokens: int = 128) -> Dict[str, Any]:
        """
        Profile inference performance.
        
        Returns dict with: tokens/sec, latency_ms, memory_used_mb, gpu_utilization
        """
        import time
        
        if self.model is None:
            raise RuntimeError("No model loaded.")
        
        # Warmup
        self.generate(prompt, max_new_tokens=1)
        torch.cuda.synchronize()
        
        # Profile
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        
        output = self.generate(prompt, max_new_tokens=num_tokens)
        
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        
        return {
            "tokens_generated": num_tokens,
            "total_time_sec": elapsed,
            "tokens_per_sec": num_tokens / elapsed,
            "latency_ms_per_token": (elapsed / num_tokens) * 1000,
            "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6,
            "gpu_name": torch.cuda.get_device_name(0),
        }
    
    def unload(self):
        """Unload model and free GPU memory."""
        if self.model is not None:
            del self.model
            self.model = None
            torch.cuda.empty_cache()
            logger.info("Model unloaded, GPU memory freed.")
