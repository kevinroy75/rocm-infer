"""
Throughput benchmark for ROCm-Infer.

Usage:
    python benchmarks/bench_throughput.py --model meta-llama/Llama-3.1-8B-Instruct --device hip:0
"""

import argparse
import time
import torch
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def benchmark_throughput(model_path: str, device: str, dtype: str = "float16",
                         batch_sizes: list = None, seq_lengths: list = None,
                         num_tokens: int = 128, warmup: int = 3, runs: int = 10):
    """
    Benchmark throughput (tokens/sec) across different configurations.
    """
    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8, 16]
    if seq_lengths is None:
        seq_lengths = [128, 256, 512, 1024]
    
    torch_dtype = getattr(torch, dtype)
    dev = torch.device(device)
    
    logger.info(f"Loading model: {model_path}")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=str(dev),
        trust_remote_code=True,
    )
    model.eval()
    
    results = []
    
    for batch_size in batch_sizes:
        for seq_len in seq_lengths:
            logger.info(f"Batch: {batch_size}, SeqLen: {seq_len}")
            
            # Create dummy inputs
            input_ids = torch.randint(0, tokenizer.vocab_size, (batch_size, seq_len), device=dev)
            attention_mask = torch.ones_like(input_ids)
            
            # Warmup
            for _ in range(warmup):
                with torch.inference_mode():
                    model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=1,
                        do_sample=False,
                    )
            torch.cuda.synchronize()
            
            # Benchmark
            torch.cuda.reset_peak_memory_stats()
            total_tokens = 0
            start = time.perf_counter()
            
            for _ in range(runs):
                with torch.inference_mode():
                    outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=num_tokens,
                        do_sample=False,
                    )
                total_tokens += batch_size * num_tokens
            
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            
            throughput = total_tokens / elapsed
            memory_mb = torch.cuda.max_memory_allocated() / 1e6
            
            results.append({
                "batch_size": batch_size,
                "seq_len": seq_len,
                "throughput_tok_s": throughput,
                "memory_mb": memory_mb,
                "latency_ms": (elapsed / runs) * 1000,
            })
            
            logger.info(f"  Throughput: {throughput:.1f} tok/s | Memory: {memory_mb:.0f} MB")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="ROCm-Infer Throughput Benchmark")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--device", type=str, default="hip:0")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--num-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=str, default=None)
    
    args = parser.parse_args()
    
    results = benchmark_throughput(
        model_path=args.model,
        device=args.device,
        dtype=args.dtype,
        batch_sizes=args.batch_sizes,
        seq_lengths=args.seq_lengths,
        num_tokens=args.num_tokens,
        warmup=args.warmup,
        runs=args.runs,
    )
    
    # Print results table
    print("\n" + "=" * 80)
    print(f"Benchmark Results: {args.model} on {args.device}")
    print("=" * 80)
    print(f"{'Batch':>6} {'SeqLen':>7} {'Throughput':>12} {'Memory':>10} {'Latency':>10}")
    print("-" * 80)
    for r in results:
        print(f"{r['batch_size']:>6} {r['seq_len']:>7} {r['throughput_tok_s']:>10.1f} t/s "
              f"{r['memory_mb']:>8.0f} MB {r['latency_ms']:>8.1f} ms")
    
    # Save to JSON if requested
    if args.output:
        import json
        Path(args.output).write_text(json.dumps(results, indent=2))
        logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
