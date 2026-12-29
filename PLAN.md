# Phase 1 plan

Goal: run Qwen3-0.6B with our own code, show that it matches Hugging Face, then make it fast with a KV cache.

Rules that hold throughout:

- `generate.py` never reaches inside the model.
- Model code never knows about requests or scheduling.
- `minillm/` never imports `transformers`. Only tests do, as a reference.
- A step is done when its tests pass and Andy can explain the code.

Files are created in the step that needs them.

## Step 0: Setup

- [x] Repo and conda environment.

## Step 1: Config

**Build** `config.py`: read `config.json` into a typed `Qwen3Config`.

**Done when**
- [x] Qwen3-0.6B's real values load, with `head_dim` read from the file (128) and not computed.
- [x] An unsupported architecture or setting, such as `rope_scaling`, raises a clear error.

## Step 2: Basic attention

**Build** `attention()` in `layers.py`: score Q against K, mask, softmax, blend V.
**Build** `Qwen3Attention` in `models/qwen3.py`: projections, heads, shared K/V heads. No Q/K norm or RoPE yet.

**Done when**
- [x] Input `[1, 5, 1024]` gives output `[1, 5, 1024]`.
- [x] Changing token 5 leaves the outputs for tokens 1-4 unchanged.
- [x] `attention()` matches PyTorch's built-in version on random input.
- [x] K/V heads repeat as `k0 k0 k1 k1`, not `k0 k1 k0 k1`.

## Step 3: RMSNorm and RoPE

**Build** `RMSNorm` and RoPE in `layers.py`, then add both to `Qwen3Attention`.

**Done when**
- [x] RMSNorm matches a small example worked out by hand.
- [x] RoPE leaves position 0 unchanged and never changes a vector's length.
- [x] Shifting Q and K by the same number of positions leaves their score unchanged.
- [x] `Qwen3Attention` matches Hugging Face's with the same random weights.

## Step 4: Full model

**Build** `Qwen3MLP`, `Qwen3Block`, and `Qwen3Model` in `models/qwen3.py`.

**Done when**
- [x] `[1, T]` token IDs give `[1, T, vocab_size]` logits.
- [x] A tiny model (2 layers, random weights) matches Hugging Face's with the same weights. No download needed.

## Step 5: Real weights

**Build** `loader.py`: download the model, check every tensor's name and shape, then load it.

**Done when**
- [x] All 311 tensors are accounted for: 310 loaded, and `lm_head.weight` skipped because it duplicates the embedding table.
- [x] Missing, unexpected, or wrongly shaped tensors raise an error naming the tensor.
- [x] Real logits match Hugging Face within a tolerance, in `float32` on the CPU, for several prompts.
- [x] Our logits on the Apple GPU (`mps`) match our CPU logits within a tolerance.

If logits differ, compare layer by layer to find the first mismatch.

## Step 6: Generate text without a cache

**Build** `tokenizer.py` and a greedy loop in `generate.py`.

**Done when**
- [x] Encoding then decoding returns the original text, and token IDs match Hugging Face's.
- [x] The chat prompt matches Hugging Face's chat template for a simple message.
- [x] Greedy output matches Hugging Face's.
- [x] Generation stops on either end token (151645 or 151643) or at the length limit.

This version stays as the known-correct reference for step 8.

## Step 7: Sampling

**Build** `sampler.py`: temperature, top-k, top-p.

**Done when**
- [x] Each setting keeps the right tokens in a small example worked out by hand.
- [x] Temperature 0 is the same as greedy.
- [x] The same seed gives the same output.
- [x] The model's recommended settings are read from `generation_config.json` (temperature 0.6, top-k 20, top-p 0.95).

## Step 8: KV cache

**Build** `cache.py`, then split `generate.py` into prefill (the whole prompt) and decode (one token at a time).

**Done when**
- [x] Feeding tokens one at a time gives the same logits as feeding them all at once, within a tolerance.
- [x] The same holds for prefill followed by decode.
- [x] Greedy output matches step 6. If it differs, check for a near-tie before assuming a bug.
- [x] Going past the cache's capacity raises an error.

## Step 9: Benchmarks

**Build** `bench/bench.py`: time to first token, decode tokens/sec, and memory, with and without the cache.

**Done when**
- [x] Results at several prompt lengths are recorded in the README, with the machine and settings used.
- [x] GPU work is synchronized before reading the clock, and warm-up runs are excluded.
- [ ] Tagged `v0.1`, the baseline for phase 2.

## Step 10: Multi-turn chat

A follow-up, once steps 0-9 are done.

**Build** chat support in `tokenizer.py`: run the `chat_template` from the model's `tokenizer_config.json` instead of the hardcoded prompt.

**Done when**
- [ ] Prompts match Hugging Face's for one message, several turns, and a system message.
- [ ] Thinking can be turned on or off, and earlier turns' thinking is handled as the template says.
- [ ] A second turn reuses the KV cache for the part of the conversation that hasn't changed.
