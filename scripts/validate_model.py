#!/usr/bin/env python3
"""
Validate LLaMA Model — Smoke Test

Build the model architecture, run a random-weight forward pass, and verify
that the output shapes are correct. Does not require pretrained weights.

Usage:
    python scripts/validate_model.py
    python scripts/validate_model.py --model-size 7b --context-size 64
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.config import Config
from src.model.llama import Llama
from src.inference.rotary import precompute_freqs_cis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_CONFIGS = {
    "7b": Config.config_7b,
    "13b": Config.config_13b,
    "30b": Config.config_30b,
    "65b": Config.config_65b,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="7b",
        choices=list(MODEL_CONFIGS.keys()),
        help="LLaMA model size to validate (default: 7b)",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=64,
        help="Context size for validation (default: 64, kept small for speed)",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=2,
        help="Override n_layer for faster validation (default: 2)",
    )
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model_size]()
    # Override layer count for fast validation
    config.n_layer = args.n_layers
    context_size = args.context_size

    logger.info("Validating LLaMA-%s architecture (n_layer=%d, context=%d)", args.model_size, config.n_layer, context_size)

    # Build model
    t0 = time.perf_counter()
    model = Llama(config)
    model.eval()
    build_time = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model built in %.2fs — %d parameters (%.1fM)", build_time, n_params, n_params / 1e6)

    # Precompute rotary embeddings
    freqs_cis = precompute_freqs_cis(config, context_size=context_size)

    # Create dummy input
    batch_size = 1
    seq_len = 16
    dummy_tokens = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    # Forward pass
    logger.info("Running forward pass with input shape %s", list(dummy_tokens.shape))
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(dummy_tokens, freqs_cis)
    fwd_time = time.perf_counter() - t0

    expected_shape = (batch_size, 1, config.vocab_size)
    actual_shape = tuple(logits.shape)

    logger.info("Output shape: %s (expected: %s)", actual_shape, expected_shape)
    logger.info("Forward pass completed in %.4fs", fwd_time)

    if actual_shape == expected_shape:
        logger.info("VALIDATION PASSED — output shape matches expected shape")
    else:
        logger.error("VALIDATION FAILED — shape mismatch!")
        sys.exit(1)

    # Verify logits are finite
    if torch.isfinite(logits).all():
        logger.info("VALIDATION PASSED — all logits are finite")
    else:
        logger.error("VALIDATION FAILED — logits contain NaN or Inf")
        sys.exit(1)

    logger.info("All validations passed.")


if __name__ == "__main__":
    main()
