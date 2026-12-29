"""Step 8: one layer's cache stores K and V in order, and refuses to overflow."""

import pytest
import torch

from minillm.cache import LayerCache


@pytest.fixture
def cache() -> LayerCache:
    return LayerCache(
        kv_heads=2, head_dim=4, capacity=6, device="cpu", dtype=torch.float32
    )


def test_returns_everything_stored_so_far(cache):
    k, v = torch.randn(2, 1, 2, 6, 4)  # 6 tokens, enough to fill it exactly

    # Three tokens at once, then one, then two
    for start, end in [(0, 3), (3, 4), (4, 6)]:
        all_k, all_v = cache.update(k[:, :, start:end], v[:, :, start:end])
        assert torch.equal(all_k, k[:, :, :end])
        assert torch.equal(all_v, v[:, :, :end])
        assert cache.length == end


def test_going_past_capacity_raises_and_changes_nothing(cache):
    k, v = torch.randn(2, 1, 2, 4, 4)
    cache.update(k, v)

    with pytest.raises(ValueError, match="need 8 tokens, capacity is 6"):
        cache.update(k, v)

    assert cache.length == 4
    assert torch.equal(cache.k[:, :, :4], k)


def test_rejects_different_numbers_of_k_and_v_tokens(cache):
    with pytest.raises(ValueError, match="do not match"):
        cache.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 1, 4))
