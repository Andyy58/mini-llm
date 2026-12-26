"""Step 3: RoPE turns pairs of numbers by an angle that depends on position."""

import math

import torch

from minillm.layers import apply_rope, rope_cos_sin

HEAD_DIM = 128
THETA = 1_000_000.0


def rotate(x: torch.Tensor, positions: list[int]) -> torch.Tensor:
    return apply_rope(x, *rope_cos_sin(torch.tensor(positions), HEAD_DIM, THETA))


def test_matches_a_hand_example():
    # 4 numbers make 2 pairs: (x0, x2) and (x1, x3).
    # With theta = 100 they turn by 1 and 1/10 radian per position.
    cos, sin = rope_cos_sin(torch.tensor([3]), head_dim=4, theta=100.0)
    x = torch.tensor([[1.0, 1.0, 0.0, 0.0]])  # both pairs start as (1, 0)

    # Turning (1, 0) by an angle gives (cos(angle), sin(angle)).
    expected = torch.tensor([[math.cos(3), math.cos(0.3), math.sin(3), math.sin(0.3)]])
    torch.testing.assert_close(apply_rope(x, cos, sin), expected)


def test_position_zero_is_unchanged():
    x = torch.randn(1, 16, 1, HEAD_DIM)
    torch.testing.assert_close(rotate(x, [0]), x)


def test_length_never_changes():
    x = torch.randn(1, 16, 3, HEAD_DIM)
    rotated = rotate(x, [1, 50, 40_000])
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))


def test_score_depends_only_on_the_distance_between_tokens():
    torch.manual_seed(0)
    q, k = torch.randn(2, 1, HEAD_DIM)

    def score(q_position: int, k_position: int) -> torch.Tensor:
        return (rotate(q, [q_position]) * rotate(k, [k_position])).sum()

    # Both pairs of positions are 5 apart. The tolerance allows for float32 rounding.
    torch.testing.assert_close(score(7, 2), score(107, 102), atol=1e-3, rtol=0)
    assert not torch.isclose(score(7, 2), score(8, 2), atol=1e-3, rtol=0)
