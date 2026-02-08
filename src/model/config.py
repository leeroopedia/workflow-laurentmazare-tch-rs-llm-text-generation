"""Model configuration for LLaMA variants.

Defines hyperparameters for LLaMA model sizes (7B, 13B, 30B, 65B).
Ported from the tch-rs Config struct in examples/llama/main.rs.
"""

from dataclasses import dataclass


@dataclass
class Config:
    """Configuration for a LLaMA model variant.

    Attributes:
        block_size: Maximum context window (sequence length).
        vocab_size: Size of the token vocabulary.
        n_layer: Number of transformer blocks.
        n_head: Number of attention heads.
        n_embd: Embedding dimension.
    """

    block_size: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int

    @classmethod
    def config_7b(cls) -> "Config":
        """LLaMA 7B configuration."""
        return cls(block_size=4096, vocab_size=32000, n_layer=32, n_head=32, n_embd=4096)

    @classmethod
    def config_13b(cls) -> "Config":
        """LLaMA 13B configuration."""
        return cls(block_size=4096, vocab_size=32000, n_layer=40, n_head=40, n_embd=5120)

    @classmethod
    def config_30b(cls) -> "Config":
        """LLaMA 30B configuration."""
        return cls(block_size=4096, vocab_size=32000, n_layer=60, n_head=52, n_embd=6656)

    @classmethod
    def config_65b(cls) -> "Config":
        """LLaMA 65B configuration."""
        return cls(block_size=4096, vocab_size=32000, n_layer=80, n_head=64, n_embd=8192)
