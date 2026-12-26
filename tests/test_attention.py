"""Steps 2 and 3: attention gives the right numbers, and tokens never see the future."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config as HFConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as HFAttention

from minillm.config import Qwen3Config
from minillm.layers import attention, rope_cos_sin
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


@pytest.fixture
def cos_sin() -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE's cos and sin for positions 0 to 4, with Qwen3-0.6B's settings."""
    return rope_cos_sin(torch.arange(5), head_dim=128, theta=1_000_000)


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


def test_output_has_the_same_shape_as_the_input(layer, cos_sin, causal_mask):
    x = torch.randn(1, 5, 1024)
    assert layer(x, *cos_sin, causal_mask).shape == x.shape


def test_earlier_tokens_ignore_later_ones(layer, cos_sin, causal_mask):
    x = torch.randn(1, 5, 1024)
    changed = x.clone()
    changed[:, 4] = torch.randn(1024)  # replace only the fifth token

    before = layer(x, *cos_sin, causal_mask)
    after = layer(changed, *cos_sin, causal_mask)
    torch.testing.assert_close(after[:, :4], before[:, :4])
    assert not torch.allclose(after[:, 4], before[:, 4])


@pytest.mark.parametrize("bias", [False, True])
def test_layer_matches_hugging_face(bias, cos_sin, causal_mask):
    raw = json.loads(CONFIG_PATH.read_text()) | {"attention_bias": bias}
    ours = Qwen3Attention(Qwen3Config.from_dict(raw))
    theirs = HFAttention(HFConfig(**raw, attn_implementation="sdpa"), layer_idx=0)

    # Give every weight a random value, since the norms start at 1, then copy them over.
    torch.manual_seed(0)
    with torch.no_grad():
        for weight in ours.parameters():
            weight.copy_(torch.randn_like(weight) * 0.05 + 0.1)
    theirs.load_state_dict(ours.state_dict())

    x = torch.randn(2, 5, 1024)
    # Hugging Face stores each angle twice, once for each number in the pair.
    their_cos_sin = tuple(torch.cat([t, t], dim=-1)[None] for t in cos_sin)
    expected, _ = theirs(x, their_cos_sin, causal_mask[None, None])

    torch.testing.assert_close(ours(x, *cos_sin, causal_mask), expected)
