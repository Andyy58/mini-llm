"""Measure speed and memory on the GPU. Run with: python bench/bench.py"""

import time
from collections.abc import Callable
from statistics import median

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from minillm.generate import Model, generate
from minillm.loader import download, load_model

PROMPT_LENGTHS = [32, 256, 1024]
NEW_TOKENS = 32
RUNS = 3


def time_generation(
    model: Model, prompt: list[int], use_cache: bool
) -> tuple[float, float]:
    """Return the seconds until the first token, then the tokens per second after it."""
    torch.mps.synchronize()
    start = time.perf_counter()

    # Each token arrives as a Python int, so the GPU has already finished computing it.
    # With no end tokens, every run produces exactly NEW_TOKENS.
    new_ids = generate(
        model, prompt, end_ids=[], max_new_tokens=NEW_TOKENS, use_cache=use_cache
    )
    times = [time.perf_counter() for _ in new_ids]

    return times[0] - start, (len(times) - 1) / (times[-1] - times[0])


@torch.no_grad()
def time_prefill(model: Model, prompt: list[int], logits_to_keep: int) -> float:
    """Return the seconds it takes to run the whole prompt through the model once."""
    torch.mps.synchronize()
    start = time.perf_counter()

    caches = model.new_cache(len(prompt))
    model(torch.tensor([prompt], device="mps"), caches, logits_to_keep=logits_to_keep)

    torch.mps.synchronize()  # the call above only queues work, so wait for it to finish
    return time.perf_counter() - start


class PeakMemory(TorchDispatchMode):
    """Inside a with block, track the most GPU memory that tensors use at once.
    PyTorch calls __torch_dispatch__ for each operation, so we can check after every one.
    """

    def __init__(self):
        super().__init__()
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.peak = max(self.peak, torch.mps.current_allocated_memory())
        return out


def warm_up(run: Callable[[], object]) -> int:
    """Do one run without timing it. Return its peak memory in bytes, minus the weights.
    The first run is slower, and so is checking memory, so do both here.
    """
    weights = torch.mps.current_allocated_memory()
    with PeakMemory() as memory:
        run()
    return memory.peak - weights


def main() -> None:
    model = load_model(download(), dtype=torch.float32).to("mps")
    # The model does the same work whatever the tokens are, so random ones will do.
    generator = torch.Generator().manual_seed(0)
    prompts = [
        torch.randint(0, 150_000, (length,), generator=generator).tolist()
        for length in PROMPT_LENGTHS
    ]

    print(f"Weights: {torch.mps.current_allocated_memory() / 1e6:.0f} MB")

    print(f"\nGenerating {NEW_TOKENS} tokens:\n")
    print(
        "| Prompt tokens | KV cache | First token (ms) | Decode (tokens/s) "
        "| Extra memory (MB) |"
    )
    print("|---:|:---|---:|---:|---:|")
    for prompt in prompts:
        for use_cache in (False, True):
            memory = warm_up(lambda: time_generation(model, prompt, use_cache))
            runs = [time_generation(model, prompt, use_cache) for _ in range(RUNS)]
            first, rate = (median(values) for values in zip(*runs))
            name = "on" if use_cache else "off"
            print(
                f"| {len(prompt)} | {name} | {first * 1000:.0f} | {rate:.1f} "
                f"| {memory / 1e6:.0f} |"
            )

    print("\nPrefill only, with the KV cache:\n")
    print("| Prompt tokens | Rows scored | Time (ms) | Extra memory (MB) |")
    print("|---:|:---|---:|---:|")
    for prompt in prompts:
        for logits_to_keep, name in ((0, "all"), (1, "last")):
            memory = warm_up(lambda: time_prefill(model, prompt, logits_to_keep))
            seconds = median(
                time_prefill(model, prompt, logits_to_keep) for _ in range(RUNS)
            )
            print(
                f"| {len(prompt)} | {name} | {seconds * 1000:.0f} | {memory / 1e6:.0f} |"
            )


if __name__ == "__main__":
    main()
