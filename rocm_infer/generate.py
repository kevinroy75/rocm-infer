"""
LLM text generation CLI for ROCm-Infer.

Usage:
    python -m rocm_infer.generate --model meta-llama/Llama-3.1-8B-Instruct --prompt "Hello"
    python -m rocm_infer.generate --model Qwen/Qwen2.5-7B --device hip:0,1 --tensor-parallel 2
"""

import argparse
import sys
import time
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="ROCm-Infer: LLM text generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Model arguments
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model ID or local path")
    parser.add_argument("--device", type=str, default="hip:0",
                        help="Target device (default: hip:0)")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Computation dtype")
    parser.add_argument("--quantization", type=str, default=None,
                        choices=["fp8", "int4", "int8"],
                        help="Quantization method")
    parser.add_argument("--tensor-parallel", type=int, default=1,
                        help="Number of GPUs for tensor parallelism")
    
    # Generation arguments
    parser.add_argument("--prompt", type=str, required=True,
                        help="Input text prompt")
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Nucleus sampling parameter")
    parser.add_argument("--top-k", type=int, default=50,
                        help="Top-k sampling parameter")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Repetition penalty")
    
    # Output arguments
    parser.add_argument("--profile", action="store_true",
                        help="Run performance profiling after generation")
    parser.add_argument("--benchmark", type=int, default=0,
                        help="Run benchmark with N tokens")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Resolve dtype
    dtype_map = {
        "float16": "float16",
        "bfloat16": "bfloat16", 
        "float32": "float32",
    }
    
    logger.info("=" * 60)
    logger.info("ROCm-Infer: Multi-Modal Inference Engine")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Dtype: {args.dtype}")
    logger.info(f"Quantization: {args.quantization or 'none'}")
    logger.info(f"Tensor Parallel: {args.tensor_parallel}")
    logger.info("-" * 60)
    
    # Initialize engine
    from .engine import InferenceEngine
    
    import torch
    dtype = getattr(torch, args.dtype)
    
    engine = InferenceEngine(
        device=args.device,
        dtype=dtype,
        enable_tunableop=True,
    )
    
    # Load model
    logger.info("Loading model...")
    start = time.perf_counter()
    
    engine.load_model(
        model_path=args.model,
        quantization=args.quantization,
        tensor_parallel=args.tensor_parallel,
    )
    
    load_time = time.perf_counter() - start
    logger.info(f"Model loaded in {load_time:.1f}s")
    
    # Generate
    logger.info(f"\nPrompt: {args.prompt[:100]}{'...' if len(args.prompt) > 100 else ''}")
    logger.info("-" * 60)
    
    start = time.perf_counter()
    output = engine.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )
    gen_time = time.perf_counter() - start
    
    print("\n" + "=" * 60)
    print("OUTPUT:")
    print("=" * 60)
    print(output)
    print("=" * 60)
    print(f"Time: {gen_time:.2f}s | Tokens: ~{args.max_tokens} | "
          f"Speed: ~{args.max_tokens/gen_time:.1f} tok/s")
    
    # Profile if requested
    if args.profile:
        logger.info("\nRunning profiler...")
        results = engine.profile(args.prompt, num_tokens=128)
        print("\n" + "=" * 60)
        print("PROFILE RESULTS:")
        print("=" * 60)
        for key, value in results.items():
            print(f"  {key}: {value}")
    
    # Benchmark if requested
    if args.benchmark > 0:
        logger.info(f"\nBenchmarking ({args.benchmark} tokens)...")
        results = engine.profile(args.prompt, num_tokens=args.benchmark)
        print(f"\nBenchmark: {results['tokens_per_sec']:.1f} tok/s | "
              f"Latency: {results['latency_ms_per_token']:.1f}ms/tok | "
              f"Memory: {results['peak_memory_mb']:.0f} MB")


if __name__ == "__main__":
    main()
