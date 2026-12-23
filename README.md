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
