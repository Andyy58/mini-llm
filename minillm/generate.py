"""Generate tokens one at a time."""

from collections.abc import Collection, Iterator
from typing import Protocol

import torch
from torch import Tensor, nn

from minillm.cache import LayerCache
from minillm.sampler import sample


class Model(Protocol):
    """What generate() needs from a model. Any class with these methods will do."""

    def __call__(
        self,
        token_ids: Tensor,
        caches: list[LayerCache] | None = None,
        logits_to_keep: int = 0,
    ) -> Tensor: ...

    def new_cache(self, capacity: int) -> list[LayerCache]: ...

    def parameters(self) -> Iterator[nn.Parameter]: ...


@torch.no_grad()
def generate(
    model: Model,
    token_ids: list[int],
    end_ids: Collection[int],
    max_new_tokens: int,
    temp: float = 0.0,
    k: int = 20,
    p: float = 0.95,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> Iterator[int]:
    """Yield the new tokens that follow token_ids, including the end token if hit.
    temp, k, p and generator are passed to sample(). The default temp is greedy.
    Without use_cache, every pass reprocesses the whole sequence: slow, but simple
    enough to check the cache against.
    """
    device = next(model.parameters()).device
    in_ids = torch.tensor([token_ids], device=device)  # (1, tokens)

    caches = model.new_cache(len(token_ids) + max_new_tokens) if use_cache else None

    for _ in range(max_new_tokens):
        logits: Tensor = model(in_ids, caches, logits_to_keep=1)[0, -1]  # (vocab,)
        out_token = sample(logits, temp, k, p, generator)
        yield out_token

        if out_token in end_ids:
            break

        next_id = torch.tensor([[out_token]], device=device)  # (1, 1)
        in_ids = next_id if use_cache else torch.cat([in_ids, next_id], dim=1)
