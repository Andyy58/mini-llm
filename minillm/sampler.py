"""Pick the next token from the model's scores."""

import torch
from torch import Tensor


def sample(
    logits: Tensor,
    temp: float,
    k: int,
    p: float,
    generator: torch.Generator | None = None,
) -> int:
    """Return one token ID, chosen at random from the likely ones.
    logits:    [vocab]
    temp:      0 always picks the most likely token; higher is more varied
    generator: makes the choices repeatable; must be on the same device as logits
    """
    if temp < 0 or k < 1 or not 0 < p <= 1:
        raise ValueError(f"Need temp >= 0, k >= 1 and 0 < p <= 1; got {temp=}, {k=}, {p=}")

    if temp == 0:
        return int(logits.argmax())

    ids, probs = likely_tokens(logits, temp, k, p)
    choice = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(ids[choice])  # choice is a place in the sorted list, not a token ID


def likely_tokens(
    logits: Tensor, temp: float, k: int, p: float
) -> tuple[Tensor, Tensor]:
    """Return the top k token IDs, most likely first, and their probabilities.
    Tokens that top-p drops get probability 0, so the rest may not total 1.
    """
    # bfloat16 is too coarse for the running total below, so use float32
    top_logits, ids = torch.topk(logits.float() / temp, min(k, logits.shape[-1]))
    probs = top_logits.softmax(dim=-1)

    # Drop a token if the ones before it already reach p. Checking the total before
    # each token, not after, keeps the one that crosses the line.
    total_before = probs.cumsum(dim=-1) - probs
    return ids, probs.masked_fill(total_before >= p, 0.0)
