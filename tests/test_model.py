"""Tests for the LLaMA model architecture."""

import torch
import pytest

from src.model.config import Config
from src.model.llama import Llama, RmsNorm, Mlp, CausalSelfAttention, Block
from src.inference.rotary import precompute_freqs_cis


@pytest.fixture
def small_config() -> Config:
    """A minimal config for fast testing."""
    return Config(block_size=128, vocab_size=256, n_layer=2, n_head=4, n_embd=64)


class TestConfig:
    def test_config_7b(self) -> None:
        c = Config.config_7b()
        assert c.n_layer == 32
        assert c.n_head == 32
        assert c.n_embd == 4096
        assert c.vocab_size == 32000

    def test_config_sizes_increase(self) -> None:
        sizes = [Config.config_7b(), Config.config_13b(), Config.config_30b(), Config.config_65b()]
        for i in range(len(sizes) - 1):
            assert sizes[i].n_layer <= sizes[i + 1].n_layer


class TestRmsNorm:
    def test_output_shape(self) -> None:
        norm = RmsNorm(64)
        x = torch.randn(2, 8, 64)
        out = norm(x)
        assert out.shape == x.shape

    def test_output_finite(self) -> None:
        norm = RmsNorm(32)
        x = torch.randn(1, 4, 32)
        out = norm(x)
        assert torch.isfinite(out).all()


class TestMlp:
    def test_output_shape(self) -> None:
        mlp = Mlp(64)
        x = torch.randn(1, 4, 64)
        out = mlp(x)
        assert out.shape == x.shape


class TestCausalSelfAttention:
    def test_output_shape(self, small_config: Config) -> None:
        attn = CausalSelfAttention(small_config.n_head, small_config.n_embd)
        freqs = precompute_freqs_cis(small_config, context_size=16)
        x = torch.randn(1, 8, small_config.n_embd)
        out = attn(x, freqs)
        assert out.shape == x.shape


class TestBlock:
    def test_output_shape(self, small_config: Config) -> None:
        block = Block(small_config)
        freqs = precompute_freqs_cis(small_config, context_size=16)
        x = torch.randn(1, 8, small_config.n_embd)
        out = block(x, freqs)
        assert out.shape == x.shape


class TestLlama:
    def test_forward_shape(self, small_config: Config) -> None:
        model = Llama(small_config)
        model.eval()
        freqs = precompute_freqs_cis(small_config, context_size=32)
        tokens = torch.randint(0, small_config.vocab_size, (1, 8))
        with torch.no_grad():
            logits = model(tokens, freqs)
        assert logits.shape == (1, 1, small_config.vocab_size)

    def test_logits_finite(self, small_config: Config) -> None:
        model = Llama(small_config)
        model.eval()
        freqs = precompute_freqs_cis(small_config, context_size=32)
        tokens = torch.randint(0, small_config.vocab_size, (1, 4))
        with torch.no_grad():
            logits = model(tokens, freqs)
        assert torch.isfinite(logits).all()


class TestRotaryEmbeddings:
    def test_freqs_shape(self, small_config: Config) -> None:
        freqs = precompute_freqs_cis(small_config, context_size=64)
        n_elem = small_config.n_embd // small_config.n_head
        expected = (1, 1, 64, n_elem // 2, 2)
        assert freqs.shape == expected

    def test_freqs_finite(self, small_config: Config) -> None:
        freqs = precompute_freqs_cis(small_config, context_size=32)
        assert torch.isfinite(freqs).all()
