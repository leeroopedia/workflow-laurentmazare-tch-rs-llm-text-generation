"""Weight loading utilities for LLaMA models.

Supports loading from safetensors format with memory-mapped I/O, mirroring
the mmap-based loading pattern in examples/llama/main.rs.
"""

import logging
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def load_safetensors_weights(
    model: nn.Module,
    path: Union[str, Path],
    dtype: torch.dtype = torch.float16,
) -> None:
    """Load safetensors weights into a model using memory-mapped I/O.

    Reads the safetensors file with mmap for memory efficiency on large models,
    then copies each tensor into the corresponding model parameter.

    Args:
        model: The PyTorch model to load weights into.
        path: Path to the .safetensors weight file.
        dtype: Data type to cast the model parameters to before loading.

    Raises:
        ImportError: If the safetensors package is not installed.
        FileNotFoundError: If the weight file does not exist.
    """
    try:
        from safetensors import safe_open
    except ImportError:
        raise ImportError(
            "safetensors package is required for weight loading. "
            "Install it with: pip install safetensors"
        )

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Weight file not found: {path}")

    # Convert model to target dtype before loading
    model.to(dtype)
    logger.info("Model converted to %s", dtype)

    # Build a name -> parameter mapping from the model
    param_dict = dict(model.named_parameters())
    buffer_dict = dict(model.named_buffers())
    all_params = {**param_dict, **buffer_dict}

    loaded_count = 0
    skipped_keys: list[str] = []

    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            if key in all_params:
                tensor = f.get_tensor(key)
                all_params[key].data.copy_(tensor)
                loaded_count += 1
            else:
                skipped_keys.append(key)

    logger.info("Loaded %d tensors from %s", loaded_count, path)
    if skipped_keys:
        logger.warning(
            "Skipped %d keys not found in model: %s",
            len(skipped_keys),
            skipped_keys[:5],
        )
