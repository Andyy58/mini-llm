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
        # Squaring and averaging lose too much precision in bfloat16, so use float32
        input_dtype = x.dtype
        x = x.float()
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms).to(input_dtype) * self.weight


def rope_cos_sin(
    positions: Tensor, head_dim: int, theta: float
) -> tuple[Tensor, Tensor]:
    """Return the cos and sin of every pair's angle at each position.
    positions: [tokens]
    returns:   two tensors of [tokens, head_dim / 2]
    """
    # Radians per position: 1 for pair 0, falling to almost 1 / theta for the last pair
    pairs = torch.arange(0, head_dim, 2, device=positions.device)
    speeds = 1.0 / theta ** (pairs / head_dim)

    angles = positions[:, None] * speeds
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each pair of numbers in x by its position's angle.
    x:        [..., tokens, head_dim]
    cos, sin: [tokens, head_dim / 2]
    returns:  [..., tokens, head_dim]
    """
    # Qwen3 pairs number i with number i + head_dim / 2, not with its neighbor
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
