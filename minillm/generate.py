"""Generate tokens one at a time."""

from collections.abc import Collection, Iterator

import torch
from torch import Tensor, nn

from minillm.sampler import sample


@torch.no_grad()
def generate(
    model: nn.Module,
    token_ids: list[int],
    end_ids: Collection[int],
    max_new_tokens: int,
    temp: float = 0.0,
    k: int = 20,
    p: float = 0.95,
    generator: torch.Generator | None = None,
) -> Iterator[int]:
    """Yield the new tokens that follow token_ids, including the end token if hit.
    temp, k, p and generator are passed to sample(). The default temp is greedy.
    """
    device = next(model.parameters()).device
    in_ids = torch.tensor([token_ids], device=device)  # (1, tokens)

    for _ in range(max_new_tokens):
        logits: Tensor = model(in_ids)[0, -1]  # (vocab,)
        out_token = sample(logits, temp, k, p, generator)
        yield out_token

        if out_token in end_ids:
            break

        next_id = torch.tensor([[out_token]], device=device)  # (1, 1)
        in_ids = torch.cat([in_ids, next_id], dim=1)
