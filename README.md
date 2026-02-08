# LLaMA Text Generation with PyTorch

> Run autoregressive text generation using a LLaMA language model, ported from the tch-rs Rust implementation to Python/PyTorch.

## Overview

### What is this?

A complete implementation of Meta's LLaMA language model for text generation, written in Python using PyTorch. Given a text prompt, the model generates a natural-language continuation token by token. The architecture is a faithful port of the [tch-rs LLaMA example](https://github.com/LaurentMazare/tch-rs/tree/main/examples/llama), preserving the same transformer design: RMS normalization, rotary positional embeddings (RoPE), causal self-attention, and SwiGLU MLP.

### Why use this?

Running LLM inference typically requires complex frameworks with many moving parts. This project provides a self-contained, readable implementation of the LLaMA transformer architecture — no external inference frameworks needed. It is useful for understanding how LLaMA works internally, for experimenting with generation parameters, or as a starting point for building custom inference pipelines.

### When to use this?

Use this workflow when you want to:

- **Learn** how LLaMA's transformer architecture works at the code level
- **Run inference** with pretrained LLaMA weights in a minimal setup
- **Experiment** with sampling parameters (temperature, context window)
- **Extend** the generation pipeline with custom logic

**Example use cases:**
- Generating text continuations from arbitrary prompts
- Studying transformer internals (attention, RoPE, SwiGLU)
- Benchmarking LLaMA inference on different hardware/precision modes
- Building a custom text generation service

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- A pretrained LLaMA checkpoint converted to safetensors format
- A LLaMA tokenizer JSON file (HuggingFace format)

**Hardware:** CPU works for small models or testing. GPU (CUDA) recommended for 7B+ parameter models. Apple Silicon (MPS) is also supported.

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-laurentmazare-tch-rs-llm-text-generation.git
cd workflow-laurentmazare-tch-rs-llm-text-generation
pip install -r requirements.txt
```

### Basic Usage

**1. Convert LLaMA weights** (one-time step):

```bash
python tools/convert_checkpoint.py path/to/consolidated.00.pth --output llama.safetensors
```

**2. Generate text:**

```bash
python scripts/generate.py \
    --weights llama.safetensors \
    --tokenizer llama-tokenizer.json \
    --prompt "Once upon a time" \
    --max-tokens 100 \
    --temperature 0.8
```

**3. Validate the model** (no weights needed):

```bash
python scripts/validate_model.py
```

---

## Project Structure

```
workflow-laurentmazare-tch-rs-llm-text-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default configuration reference
├── src/
│   ├── __init__.py
│   ├── model/
│   │   ├── __init__.py
│   │   ├── config.py             # Model size configs (7B/13B/30B/65B)
│   │   └── llama.py              # Full LLaMA architecture
│   ├── tokenizer/
│   │   ├── __init__.py
│   │   └── sentencepiece.py      # BPE tokenizer
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── rotary.py             # Rotary positional embeddings
│   │   └── generator.py          # Autoregressive generation loop
│   └── utils/
│       ├── __init__.py
│       └── weights.py            # Safetensors weight loading
├── scripts/
│   ├── generate.py               # Main text generation entry point
│   └── validate_model.py         # Architecture smoke test
├── tools/
│   └── convert_checkpoint.py     # Weight conversion (LLaMA .pth → safetensors)
└── tests/
    ├── __init__.py
    └── test_model.py             # Unit tests for model components
```

**Why this structure?** The code is organized by responsibility: `src/model/` defines the architecture, `src/tokenizer/` handles text encoding, `src/inference/` manages the generation loop, and `src/utils/` provides weight loading. This separation makes it straightforward to swap components (e.g., use a different tokenizer) or extend the pipeline (e.g., add beam search).

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--weights` | Path to safetensors weight file | (required) |
| `--tokenizer` | Path to tokenizer JSON file | (required) |
| `--model-size` | LLaMA variant: `7b`, `13b`, `30b`, `65b` | `7b` |
| `--max-tokens` | Number of tokens to generate | `100` |
| `--temperature` | Sampling randomness (lower = deterministic) | `1.0` |
| `--dtype` | Weight precision: `float32`, `float16`, `bfloat16` | `float16` |
| `--context-size` | Maximum context window in tokens | `512` |
| `--device` | Compute device (`cpu`, `cuda`, `mps`) | auto-detect |

### Model Sizes

| Variant | Layers | Heads | Embedding Dim | Approx. Parameters |
|---------|--------|-------|---------------|-------------------|
| 7B | 32 | 32 | 4096 | ~6.7B |
| 13B | 40 | 40 | 5120 | ~13B |
| 30B | 60 | 52 | 6656 | ~33B |
| 65B | 80 | 64 | 8192 | ~65B |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 6 steps, matching the [tch-rs implementation](https://github.com/LaurentMazare/tch-rs/blob/main/examples/llama/main.rs):

1. **Convert pretrained weights** — Remap Meta's LLaMA checkpoint names to match the model architecture and save in safetensors format for efficient memory-mapped loading.

2. **Build model architecture** — Construct the full LLaMA transformer: token embedding → N transformer blocks (RmsNorm → CausalSelfAttention → RmsNorm → SwiGLU MLP) → final RmsNorm → linear head.

3. **Load weights** — Load safetensors weights via memory-mapped I/O and copy into model parameters.

4. **Precompute rotary embeddings** — Generate the fixed RoPE frequency tensor used by all attention layers.

5. **Tokenize input** — Encode the text prompt into token IDs using the BPE tokenizer.

6. **Autoregressive generation** — Generate tokens one at a time: forward pass → temperature-scaled softmax → multinomial sampling → append token → repeat.

### Obtaining Weights and Tokenizer

The LLaMA tokenizer can be obtained from:
```
https://huggingface.co/hf-internal-testing/llama-tokenizer/blob/main/tokenizer.json
```

LLaMA weights require access through Meta's official channels or compatible model repositories.

### Advanced Options

```bash
# Generate with low temperature (more deterministic)
python scripts/generate.py --weights llama.safetensors --tokenizer llama-tokenizer.json \
    --temperature 0.3 --max-tokens 200

# Use bfloat16 precision on GPU
python scripts/generate.py --weights llama.safetensors --tokenizer llama-tokenizer.json \
    --dtype bfloat16 --device cuda

# Force CPU execution
python scripts/generate.py --weights llama.safetensors --tokenizer llama-tokenizer.json \
    --device cpu --dtype float32
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Validating Without Weights

The validation script builds the model with random weights and runs a forward pass to verify shapes:

```bash
python scripts/validate_model.py --model-size 7b --n-layers 2 --context-size 64
```

---

## References

- [tch-rs LLaMA implementation](https://github.com/LaurentMazare/tch-rs/tree/main/examples/llama) — Original Rust implementation this project is ported from
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — The paper describing the LLaMA architecture
- [Rotary Position Embedding (RoPE)](https://arxiv.org/abs/2104.09864) — The positional encoding method used in LLaMA
- [SentencePiece](https://github.com/google/sentencepiece) — The tokenization method used by LLaMA

---

## License

This project is provided for educational and research purposes. LLaMA model weights are subject to Meta's license agreement.
