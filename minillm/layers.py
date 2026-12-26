"""Operations shared by any model."""

import torch
from torch import Tensor, nn


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
    """Return the attention-weighted blend of v for each query.
    q:       [batch, q_heads,  q_tokens,  head_dim]
    k, v:    [batch, kv_heads, kv_tokens,  head_dim]
    mask:    [...,   q_tokens, kv_tokens] with True for keep
    returns: [batch, q_heads,  q_tokens,  head_dim]
    """
    _, num_q_heads, _, head_dim = q.shape
    _, num_kv_heads, _, _ = k.shape

    # Make sure k and v have the same number of heads as q
    k = torch.repeat_interleave(k, num_q_heads // num_kv_heads, dim=1)
    v = torch.repeat_interleave(v, num_q_heads // num_kv_heads, dim=1)

    # Compute attention scores and scale
    k = torch.transpose(k, -1, -2)
    scores = (q @ k) / head_dim**0.5

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    # Softmax scores and retrieve attention-weighted values
    weights = scores.softmax(dim=-1)
    return weights @ v


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight
