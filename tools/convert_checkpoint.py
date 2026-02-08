#!/usr/bin/env python3
"""
Convert LLaMA Checkpoint — Weight Conversion Tool

Converts original LLaMA .pth checkpoint files to safetensors format with
parameter name remapping to match the tch-rs/PyTorch model architecture.

This script remaps parameter names from Meta's LLaMA naming convention to
the naming convention used in this project's model implementation.

Usage:
    python tools/convert_checkpoint.py path/to/consolidated.00.pth
    python tools/convert_checkpoint.py path/to/consolidated.00.pth --output weights/llama.safetensors
    python tools/convert_checkpoint.py path/to/consolidated.00.pth --dtype float32

Adapted from: https://github.com/LaurentMazare/tch-rs/blob/main/examples/llama/convert_checkpoint.py
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def convert_state_dict(
    state_dict: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.float16,
) -> Dict[str, torch.Tensor]:
    """Remap LLaMA checkpoint parameter names and convert dtype.

    Maps from Meta's naming convention (tok_embeddings, layers.N.attention.wq, etc.)
    to the tch-rs-compatible names (transformer.wte, transformer.h.N.attn.c_attn, etc.).

    Args:
        state_dict: Original LLaMA state dict.
        dtype: Target precision for the converted weights.

    Returns:
        Converted state dict with remapped names.
    """
    logger.info("Converting state dict (dtype=%s)...", dtype)

    def get_and_remove(key: str) -> torch.Tensor:
        v = state_dict[key].to(dtype)
        del state_dict[key]
        return v

    converted: Dict[str, torch.Tensor] = {}
    converted["wte.weight"] = get_and_remove("tok_embeddings.weight")
    converted["lm_head.weight"] = get_and_remove("output.weight")
    converted["ln_f.scale"] = get_and_remove("norm.weight")

    layer_indices = sorted(
        set(k.split(".")[1] for k in state_dict if k.startswith("layers"))
    )

    for layer_idx in layer_indices:
        logger.info("Converting layer %s", layer_idx)

        # Attention: concatenate wq, wk, wv into c_attn
        converted[f"blocks.{layer_idx}.attn.c_attn.weight"] = torch.cat(
            (
                get_and_remove(f"layers.{layer_idx}.attention.wq.weight"),
                get_and_remove(f"layers.{layer_idx}.attention.wk.weight"),
                get_and_remove(f"layers.{layer_idx}.attention.wv.weight"),
            )
        )
        converted[f"blocks.{layer_idx}.attn.c_proj.weight"] = get_and_remove(
            f"layers.{layer_idx}.attention.wo.weight"
        )

        # MLP
        converted[f"blocks.{layer_idx}.mlp.c_fc1.weight"] = get_and_remove(
            f"layers.{layer_idx}.feed_forward.w1.weight"
        )
        converted[f"blocks.{layer_idx}.mlp.c_proj.weight"] = get_and_remove(
            f"layers.{layer_idx}.feed_forward.w2.weight"
        )
        converted[f"blocks.{layer_idx}.mlp.c_fc2.weight"] = get_and_remove(
            f"layers.{layer_idx}.feed_forward.w3.weight"
        )

        # RMS Norm
        converted[f"blocks.{layer_idx}.rms_1.scale"] = get_and_remove(
            f"layers.{layer_idx}.attention_norm.weight"
        )
        converted[f"blocks.{layer_idx}.rms_2.scale"] = get_and_remove(
            f"layers.{layer_idx}.ffn_norm.weight"
        )

    logger.info("Converted %d tensors", len(converted))
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to original LLaMA .pth checkpoint (e.g., consolidated.00.pth)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="llama.safetensors",
        help="Output safetensors file path (default: llama.safetensors)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=list(DTYPE_MAP.keys()),
        help="Target precision (default: float16)",
    )
    args = parser.parse_args()

    try:
        from safetensors.torch import save_file
    except ImportError:
        logger.error("safetensors package required. Install: pip install safetensors")
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error("Checkpoint not found: %s", checkpoint_path)
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = DTYPE_MAP[args.dtype]

    logger.info("Loading checkpoint: %s", checkpoint_path)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)

    converted = convert_state_dict(checkpoint, dtype=dtype)
    del checkpoint

    logger.info("Saving to: %s", output_path)
    save_file(converted, str(output_path))
    logger.info("Conversion complete!")


if __name__ == "__main__":
    main()
