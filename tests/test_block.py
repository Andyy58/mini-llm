"""Step 4: one block matches Hugging Face's with the same random weights."""

import json
from pathlib import Path

import torch
from transformers import Qwen3Config as HFConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as HFBlock

from minillm.config import Qwen3Config
from minillm.layers import rope_cos_sin
from minillm.models.qwen3 import Qwen3Block

CONFIG_PATH = Path(__file__).parent / "fixtures" / "qwen3-0.6b-config.json"


def test_block_matches_hugging_face_and_keeps_its_input():
    raw = json.loads(CONFIG_PATH.read_text())
    ours = Qwen3Block(Qwen3Config.from_dict(raw))
    theirs = HFBlock(HFConfig(**raw, attn_implementation="sdpa"), layer_idx=0)

    # Norm weights all start at 1, which would hide a swap, so randomize them.
    torch.manual_seed(0)
    with torch.no_grad():
        for name, weight in ours.named_parameters():
            if "norm" in name:
                weight.copy_(torch.rand_like(weight) + 0.5)
    theirs.load_state_dict(ours.state_dict())

    x = torch.randn(2, 5, 1024)
    original = x.clone()
    cos, sin = rope_cos_sin(torch.arange(5), head_dim=128, theta=1_000_000)
    mask = torch.ones(5, 5, dtype=torch.bool).tril()

    actual = ours(x, cos, sin, mask)
    assert torch.equal(x, original)  # the block must not modify its caller's tensor

    # Hugging Face stores each angle twice, once for each number in the pair.
    their_cos_sin = tuple(torch.cat([t, t], dim=-1)[None] for t in (cos, sin))
    expected = theirs(
        x, attention_mask=mask[None, None], position_embeddings=their_cos_sin
    )
    torch.testing.assert_close(actual, expected)
