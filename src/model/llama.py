"""LLaMA transformer model architecture.

Implements the full LLaMA model including RMS normalization, rotary positional
embeddings (RoPE), causal self-attention, and SwiGLU MLP. Ported from the
tch-rs implementation in examples/llama/main.rs.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import Config


class RmsNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Args:
        size: Dimension of the input features.
        eps: Small constant for numerical stability.
    """

    def __init__(self, size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(size))
        self.eps = eps
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = (x * x).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm + self.eps)
        return self.scale.view(1, 1, self.size) * x_normed


class Mlp(nn.Module):
    """SwiGLU MLP block used in LLaMA.

    Uses a gated linear unit with SiLU activation, matching the LLaMA
    architecture: output = c_proj(silu(c_fc1(x)) * c_fc2(x)).

    Args:
        n_embd: Input/output embedding dimension.
    """

    def __init__(self, n_embd: int) -> None:
        super().__init__()
        n_hidden = 8 * n_embd // 3
        n_hidden = (n_hidden - 1) // 256 * 256 + 256
        self.c_fc1 = nn.Linear(n_embd, n_hidden, bias=False)
        self.c_fc2 = nn.Linear(n_embd, n_hidden, bias=False)
        self.c_proj = nn.Linear(n_hidden, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.silu(self.c_fc1(x)) * self.c_fc2(x))


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings to the input tensor.

    Args:
        x: Input tensor of shape [batch, heads, seq_len, head_dim].
        freqs_cis: Precomputed frequency tensor of shape [1, 1, seq_len, head_dim/2, 2].

    Returns:
        Tensor with rotary embeddings applied, same shape as input.
    """
    dims = list(x.shape)
    v = dims.pop()
    dims.extend([v // 2, 2])
    x = x.reshape(dims)

    re_x = x[..., 0:1]
    im_x = x[..., 1:2]
    re_f = freqs_cis[..., 0:1]
    im_f = freqs_cis[..., 1:2]

    re = re_x * re_f - im_x * im_f
    im = re_x * im_f + im_x * re_f
    rope = torch.cat([re, im], dim=-1)

    dims = list(rope.shape)
    v1 = dims.pop()
    v2 = dims.pop()
    dims.append(v1 * v2)
    return rope.reshape(dims)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with rotary positional embeddings.

    Args:
        n_head: Number of attention heads.
        n_embd: Embedding dimension.
    """

    def __init__(self, n_head: int, n_embd: int) -> None:
        super().__init__()
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.c_attn(x)
        q = qkv[:, :, : self.n_embd]
        k = qkv[:, :, self.n_embd : 2 * self.n_embd]
        v = qkv[:, :, 2 * self.n_embd :]

        head_dim = c // self.n_head
        q = q.reshape(b, t, self.n_head, head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.n_head, head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.n_head, head_dim).transpose(1, 2)

        # Slice freqs_cis to match the actual sequence length
        freqs_cis_t = freqs_cis[:, :, :t, :, :]

        q = apply_rotary_emb(q, freqs_cis_t)
        k = apply_rotary_emb(k, freqs_cis_t)

        att = q @ k.transpose(-2, -1) / math.sqrt(head_dim)
        mask = torch.ones(t, t, dtype=x.dtype, device=x.device).tril().reshape(1, 1, t, t)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).reshape(b, t, c)
        return self.c_proj(y)


class Block(nn.Module):
    """Single transformer block with pre-norm residual connections.

    Args:
        config: Model configuration.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.rms_1 = RmsNorm(config.n_embd)
        self.attn = CausalSelfAttention(config.n_head, config.n_embd)
        self.rms_2 = RmsNorm(config.n_embd)
        self.mlp = Mlp(config.n_embd)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.rms_1(x), freqs_cis) + x
        x = self.mlp(self.rms_2(x)) + x
        return x


class Llama(nn.Module):
    """Full LLaMA language model.

    Consists of token embeddings, N transformer blocks, final RMS normalization,
    and a linear language model head projecting to vocabulary logits.

    Args:
        config: Model configuration specifying size and architecture.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = RmsNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        """Run the forward pass.

        Args:
            x: Token IDs of shape [batch, seq_len].
            freqs_cis: Precomputed rotary embedding frequencies.

        Returns:
            Logits for the last token position, shape [batch, 1, vocab_size].
        """
        _, t = x.shape
        x = self.wte(x)
        for block in self.blocks:
            x = block(x, freqs_cis)
        x = self.ln_f(x)
        x = x[:, t - 1 : t, :]
        return self.lm_head(x)
