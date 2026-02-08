"""SentencePiece BPE tokenizer for LLaMA.

A Python port of the Rust BPE tokenizer from tch-rs (examples/llama/sentencepiece.rs).
Reads a HuggingFace tokenizer JSON file and performs byte-pair encoding.
"""

import json
from pathlib import Path
from typing import Union

DELIM = "\u2581"  # SentencePiece word-boundary marker (lower one-eighth block)


class Tokenizer:
    """BPE tokenizer compatible with LLaMA's SentencePiece vocabulary.

    Loads a HuggingFace-format tokenizer JSON file containing a BPE model
    with vocab and merges.

    Args:
        encoder: Mapping from byte sequences to token IDs.
        decoder: Mapping from token IDs to string pieces.
        bpe_ranks: Mapping from merge pairs to their priority rank.
    """

    def __init__(
        self,
        encoder: dict[bytes, int],
        decoder: dict[int, str],
        bpe_ranks: dict[tuple[bytes, bytes], int],
    ) -> None:
        self.encoder = encoder
        self.decoder = decoder
        self.bpe_ranks = bpe_ranks

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "Tokenizer":
        """Load a tokenizer from a HuggingFace tokenizer JSON file.

        Args:
            path: Path to the tokenizer JSON file (must contain a BPE model
                  with 'model.vocab' and 'model.merges').

        Returns:
            Initialized Tokenizer instance.

        Raises:
            ValueError: If the model type is not BPE.
        """
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)

        model = config["model"]
        if model.get("type") != "BPE":
            raise ValueError(f"Model type is not BPE: {model.get('type')}")

        vocab = model["vocab"]

        # Identify single-byte tokens in the vocabulary
        single_chars: set[int] = set()
        for key in vocab:
            b = key.encode("utf-8")
            if len(b) == 1:
                single_chars.add(b[0])

        # Build encoder: map byte sequences -> token IDs
        encoder: dict[bytes, int] = {}
        for key, value in reversed(list(vocab.items())):
            # Handle hex-encoded byte tokens like <0x0A>
            if key.startswith("<0x") and key.endswith(">"):
                hex_str = key[3:-1]
                try:
                    byte_val = int(hex_str, 16)
                    if byte_val not in single_chars:
                        encoder[bytes([byte_val])] = value
                        continue
                except ValueError:
                    pass
            encoder[key.encode("utf-8")] = value

        # Build BPE merge rankings
        bpe_ranks: dict[tuple[bytes, bytes], int] = {}
        for i, merge in enumerate(model["merges"]):
            parts = merge.split(" ", 1)
            if len(parts) == 2:
                bpe_ranks[(parts[0].encode("utf-8"), parts[1].encode("utf-8"))] = i

        # Build decoder: token ID -> string piece
        decoder: dict[int, str] = {}
        for k, v in encoder.items():
            decoded = k.decode("utf-8", errors="replace").replace(DELIM, " ")
            decoder[v] = decoded

        return cls(encoder=encoder, decoder=decoder, bpe_ranks=bpe_ranks)

    def _get_pairs(self, word: list[bytes]) -> set[tuple[bytes, bytes]]:
        """Get all adjacent pairs in a word."""
        pairs: set[tuple[bytes, bytes]] = set()
        for i in range(1, len(word)):
            pairs.add((word[i - 1], word[i]))
        return pairs

    def _bpe(self, s: str) -> list[int]:
        """Apply BPE encoding to a string.

        Args:
            s: Input string to encode.

        Returns:
            List of token IDs.
        """
        word = [c.encode("utf-8") for c in s]
        if not word:
            return []

        while len(word) > 1:
            pairs = self._get_pairs(word)
            best = None
            for p in pairs:
                rank = self.bpe_ranks.get(p)
                if rank is not None:
                    if best is None or rank < best[0]:
                        best = (rank, p)

            if best is None:
                break

            first, second = best[1]
            new_word: list[bytes] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        return [self.encoder[tok] for tok in word if tok in self.encoder]

    def encode(self, s: str) -> list[int]:
        """Encode a string into a list of token IDs.

        Prepends the SentencePiece word-boundary marker and replaces spaces
        with the marker before running BPE.

        Args:
            s: Input text to tokenize.

        Returns:
            List of integer token IDs.
        """
        s = DELIM + s.replace(" ", DELIM)
        return self._bpe(s)

    def decode(self, tokens: list[int]) -> str:
        """Decode a list of token IDs back into text.

        Args:
            tokens: List of token IDs to decode.

        Returns:
            Decoded text string.
        """
        return "".join(self.decoder.get(t, "") for t in tokens)
