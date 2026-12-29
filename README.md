# mini-llm

An LLM inference engine built from scratch, using PyTorch only for tensors and basic layers.
It starts with one model, Qwen3-0.6B.

- **Phase 1:** a correct model runtime with a KV cache. See [PLAN.md](PLAN.md).
- **Phase 2:** continuous batching and a paged KV cache.

## Setup

```bash
conda env create -f environment.yml
conda activate mini-llm
pytest
```

Tests that need the real model are skipped by default. Run them with `pytest -m real_model`.

## Benchmarks

Run with `python bench/bench.py`. These are from an M4 Pro MacBook with 24 GB of memory, on its GPU (`mps`) with PyTorch 2.16.
Weights are float32 (2.4 GB), decoding is greedy, and each time is the median of 3 runs after a warm-up.
Extra memory is the most that tensors used at once, not counting the weights.

Generating 32 tokens:

| Prompt tokens | KV cache | First token (ms) | Decode (tokens/s) | Extra memory (MB) |
|---:|:---|---:|---:|---:|
| 32 | off | 20 | 39.5 | 4 |
| 32 | on | 20 | 65.4 | 16 |
| 256 | off | 73 | 12.2 | 31 |
| 256 | on | 74 | 59.8 | 101 |
| 1024 | off | 337 | 2.8 | 197 |
| 1024 | on | 362 | 46.2 | 421 |

Processing only the prompt, scoring the vocabulary for every token or just the last (`logits_to_keep=1`, which `generate()` uses):

| Prompt tokens | Rows scored | Time (ms) | Extra memory (MB) |
|---:|:---|---:|---:|
| 32 | all | 27 | 28 |
| 32 | last | 19 | 9 |
| 256 | all | 92 | 220 |
| 256 | last | 74 | 79 |
| 1024 | all | 431 | 889 |
| 1024 | last | 339 | 419 |
