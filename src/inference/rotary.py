"""Rotary positional embedding precomputation.

Computes frequency tensors for RoPE (Rotary Position Embedding) used in
LLaMA's attention layers. Ported from precompute_freqs_cis in
examples/llama/main.rs.
"""

import torch

from src.model.config import Config


def precompute_freqs_cis(config: Config, context_size: int = 512) -> torch.Tensor:
    """Precompute the cosine/sine frequency tensor for rotary embeddings.

    Generates a fixed tensor of shape [1, 1, context_size, n_elem/2, 2]
    where the last dimension holds [cos, sin] pairs.

    Args:
        config: Model configuration (uses n_embd and n_head).
        context_size: Maximum sequence length for position encodings.

    Returns:
        Frequency tensor for rotary embeddings.
    """
    n_elem = config.n_embd // config.n_head
    theta = [1.0 / (10000.0 ** (i / n_elem)) for i in range(0, n_elem, 2)]
    arange = [float(i) for i in range(context_size)]

    theta_t = torch.tensor(theta, dtype=torch.float32)
    arange_t = torch.tensor(arange, dtype=torch.float32)

    idx_theta = torch.outer(arange_t, theta_t)
    shape = [1, 1, context_size, n_elem // 2, 1]
    idx_theta_cos = idx_theta.cos().reshape(shape)
    idx_theta_sin = idx_theta.sin().reshape(shape)

    return torch.cat([idx_theta_cos, idx_theta_sin], dim=-1)
