"""Step 2: attention gives the right numbers, and tokens never see the future."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from minillm.config import Qwen3Config
from minillm.layers import attention
from minillm.models.qwen3 import Qwen3Attention

CONFIG_PATH = Path(__file__).parent / "fixtures" / "qwen3-0.6b-config.json"


@pytest.fixture
def layer() -> Qwen3Attention:
    """Qwen3-0.6B's sizes with random weights, the same on every run."""
    torch.manual_seed(0)
    return Qwen3Attention(Qwen3Config.from_file(CONFIG_PATH))


@pytest.fixture
def causal_mask() -> torch.Tensor:
    """For 5 tokens: each one may look at itself and the tokens before it."""
    return torch.ones(5, 5, dtype=torch.bool).tril()


@pytest.mark.parametrize("masked", [True, False])
def test_attention_matches_pytorch(masked):
    torch.manual_seed(0)
    # 3 queries against 5 keys, so mixing up the two token counts fails.
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)
    mask = torch.ones(3, 5, dtype=torch.bool).tril() if masked else None

    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(attention(q, k, v, mask), expected)


def test_neighboring_query_heads_share_a_kv_head():
    # With one token, its weight is always 1, so each head returns its v unchanged.
    q = torch.randn(1, 4, 1, 1)
    k = torch.randn(1, 2, 1, 1)
    v = torch.tensor([10.0, 20.0]).view(1, 2, 1, 1)  # K/V head 0 holds 10, head 1 holds 20

    assert attention(q, k, v).flatten().tolist() == [10, 10, 20, 20]


def test_output_has_the_same_shape_as_the_input(layer, causal_mask):
    x = torch.randn(1, 5, 1024)
    assert layer(x, causal_mask).shape == x.shape


def test_earlier_tokens_ignore_later_ones(layer, causal_mask):
    x = torch.randn(1, 5, 1024)
    changed = x.clone()
    changed[:, 4] = torch.randn(1024)  # replace only the fifth token

    before, after = layer(x, causal_mask), layer(changed, causal_mask)
    torch.testing.assert_close(after[:, :4], before[:, :4])
    assert not torch.allclose(after[:, 4], before[:, 4])
