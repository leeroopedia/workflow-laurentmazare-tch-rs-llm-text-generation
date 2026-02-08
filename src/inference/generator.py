"""Autoregressive text generation with LLaMA.

Implements the token-by-token generation loop with temperature-controlled
multinomial sampling. Ported from the generation loop in examples/llama/main.rs.
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from src.model.llama import Llama
from src.tokenizer.sentencepiece import Tokenizer

logger = logging.getLogger(__name__)


class TextGenerator:
    """Autoregressive text generator using a LLaMA model.

    Args:
        model: The LLaMA model instance.
        tokenizer: The BPE tokenizer.
        freqs_cis: Precomputed rotary embedding frequencies.
        context_size: Maximum context window size.
        device: Torch device for computation.
    """

    def __init__(
        self,
        model: Llama,
        tokenizer: Tokenizer,
        freqs_cis: torch.Tensor,
        context_size: int = 512,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.freqs_cis = freqs_cis
        self.context_size = context_size
        self.device = device or torch.device("cpu")

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 1.0,
    ) -> str:
        """Generate text continuation from a prompt.

        Encodes the prompt, then generates tokens autoregressively using
        temperature-scaled softmax sampling.

        Args:
            prompt: Input text to continue from.
            max_tokens: Number of tokens to generate.
            temperature: Sampling temperature (lower = more deterministic).

        Returns:
            Generated text (excluding the original prompt).
        """
        tokens = self.tokenizer.encode(prompt)
        new_tokens: list[int] = []

        logger.info("Prompt encoded to %d tokens, generating %d new tokens", len(tokens), max_tokens)

        for step in range(max_tokens):
            # Slice context window
            ctx = tokens[max(0, len(tokens) - self.context_size) :]
            ctx_tensor = torch.tensor(ctx, dtype=torch.long, device=self.device).unsqueeze(0)

            # Forward pass — get logits for last position
            logits = self.model(ctx_tensor, self.freqs_cis)

            # Temperature-scaled softmax sampling
            probs = F.softmax(logits[0, 0] / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1, replacement=True).item()

            tokens.append(next_token)
            new_tokens.append(next_token)

            if (step + 1) % 10 == 0:
                logger.info("Generated %d/%d tokens", step + 1, max_tokens)

        generated_text = self.tokenizer.decode(new_tokens)
        logger.info("Generation complete: %d tokens produced", len(new_tokens))
        return generated_text
