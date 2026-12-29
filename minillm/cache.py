"""Save K and V so earlier tokens don't have to be processed again."""

import torch
from torch import Tensor


class LayerCache:
    """One layer's saved K and V."""

    def __init__(
        self,
        kv_heads: int,
        head_dim: int,
        capacity: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        shape = (1, kv_heads, capacity, head_dim)
        self.k = torch.empty(shape, device=device, dtype=dtype)
        self.v = torch.empty(shape, device=device, dtype=dtype)
        self.length = 0

    def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Add the new K and V, then return everything stored so far.
        k, v:    [1, kv_heads, new_tokens, head_dim]
        returns: [1, kv_heads, stored_tokens, head_dim]
        """
        start = self.length
        if v.shape[2] != k.shape[2]:
            raise ValueError(
                f"K and V input tensors do not match in size, K: {k.shape[2]}, V: {v.shape[2]}"
            )
        end = start + k.shape[2]
        if end > self.k.shape[2]:
            raise ValueError(
                f"KV cache is full: need {end} tokens, capacity is {self.k.shape[2]}"
            )
        self.k[:, :, start:end] = k
        self.v[:, :, start:end] = v
        self.length = end

        return self.k[:, :, :end], self.v[:, :, :end]
