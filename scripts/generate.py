#!/usr/bin/env python3
"""
LLaMA Text Generation — Main Entry Point

Generate text using a pretrained LLaMA model loaded from safetensors weights.

Usage:
    python scripts/generate.py --weights llama.safetensors --tokenizer llama-tokenizer.json
    python scripts/generate.py --weights llama.safetensors --tokenizer llama-tokenizer.json --prompt "Once upon a time"
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.config import Config
from src.model.llama import Llama
from src.inference.rotary import precompute_freqs_cis
from src.inference.generator import TextGenerator
from src.tokenizer.sentencepiece import Tokenizer
from src.utils.weights import load_safetensors_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_PROMPT = r"""
EDWARD:
I wonder how our princely father 'scaped,
Or whether he be 'scaped away or no
From Clifford's and Northumberland's pursuit:
Had he been ta'en, we should have heard the news;
Had he been slain, we should have heard the news;
Or had he 'scaped, methinks we should have heard
The happy tidings of his good escape.
How fares my brother? why is he so sad?

RICHARD:
"""

MODEL_CONFIGS = {
    "7b": Config.config_7b,
    "13b": Config.config_13b,
    "30b": Config.config_30b,
    "65b": Config.config_65b,
}

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to safetensors weight file (e.g., llama.safetensors)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Path to HuggingFace tokenizer JSON file (e.g., llama-tokenizer.json)",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="7b",
        choices=list(MODEL_CONFIGS.keys()),
        help="LLaMA model size variant (default: 7b)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Input text prompt for generation",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Number of tokens to generate (default: 100)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature — lower is more deterministic (default: 1.0)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=list(DTYPE_MAP.keys()),
        help="Computation dtype (default: float16)",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=512,
        help="Maximum context window size (default: 512)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cpu, cuda, cuda:0, mps). Auto-detected if not set.",
    )
    return parser.parse_args()


def select_device(device_str: str | None) -> torch.device:
    """Select the computation device, auto-detecting GPU if available."""
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    dtype = DTYPE_MAP[args.dtype]
    config = MODEL_CONFIGS[args.model_size]()

    logger.info("Device: %s | Dtype: %s | Model: LLaMA-%s", device, dtype, args.model_size)

    # Step 1: Load tokenizer
    logger.info("Loading tokenizer from %s", args.tokenizer)
    tokenizer = Tokenizer.from_file(args.tokenizer)

    # Step 2: Build model architecture
    logger.info("Building LLaMA model (%s)...", args.model_size)
    t0 = time.perf_counter()
    model = Llama(config)
    logger.info("Model built in %.2fs", time.perf_counter() - t0)

    # Step 3: Load pretrained weights
    logger.info("Loading weights from %s", args.weights)
    t0 = time.perf_counter()
    load_safetensors_weights(model, args.weights, dtype=dtype)
    logger.info("Weights loaded in %.2fs", time.perf_counter() - t0)

    # Step 4: Move to device and set eval mode
    model = model.to(device)
    model.eval()

    # Step 5: Precompute rotary embeddings
    freqs_cis = precompute_freqs_cis(config, context_size=args.context_size).to(device)

    # Step 6: Generate text
    generator = TextGenerator(
        model=model,
        tokenizer=tokenizer,
        freqs_cis=freqs_cis,
        context_size=args.context_size,
        device=device,
    )

    logger.info("Starting generation (max_tokens=%d, temperature=%.2f)", args.max_tokens, args.temperature)
    t0 = time.perf_counter()
    generated = generator.generate(
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    elapsed = time.perf_counter() - t0
    tokens_per_sec = args.max_tokens / elapsed if elapsed > 0 else 0

    print("\n" + "=" * 60)
    print("GENERATED TEXT")
    print("=" * 60)
    print(generated)
    print("=" * 60)
    logger.info("Generated %d tokens at %.1f tok/s", args.max_tokens, tokens_per_sec)


if __name__ == "__main__":
    main()
