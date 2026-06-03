"""
Vision-Language inference CLI for ROCm-Infer.

Usage:
    python -m rocm_infer.vision --model liuhaotian/llava-v1.6-mistral-7b --image ./img.jpg --prompt "Describe"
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
    parser = argparse.ArgumentParser(description="ROCm-Infer: Vision-Language inference")
    
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model ID or local path")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--prompt", type=str, required=True,
                        help="Text prompt for the model")
    parser.add_argument("--device", type=str, default="hip:0",
                        help="Target device")
    parser.add_argument("--dtype", type=str, default="float16",
                        help="Computation dtype")
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    logger.info("=" * 60)
    logger.info("ROCm-Infer: Vision-Language Inference")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model}")
    logger.info(f"Image: {args.image}")
    logger.info(f"Device: {args.device}")
    logger.info("-" * 60)
    
    import torch
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from PIL import Image
    
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    
    # Load image
    image = Image.open(args.image).convert("RGB")
    logger.info(f"Image loaded: {image.size}")
    
    # Load model and processor
    logger.info("Loading model...")
    start = time.perf_counter()
    
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=str(device),
        trust_remote_code=True,
    )
    model.eval()
    
    load_time = time.perf_counter() - start
    logger.info(f"Model loaded in {load_time:.1f}s")
    
    # Process inputs
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]
    
    prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt_text, images=image, return_tensors="pt").to(device, dtype)
    
    # Generate
    logger.info("Generating...")
    start = time.perf_counter()
    
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            do_sample=args.temperature > 0,
        )
    
    gen_time = time.perf_counter() - start
    
    # Decode
    generated = processor.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )
    
    print("\n" + "=" * 60)
    print("OUTPUT:")
    print("=" * 60)
    print(generated)
    print("=" * 60)
    print(f"Time: {gen_time:.2f}s")


if __name__ == "__main__":
    main()
