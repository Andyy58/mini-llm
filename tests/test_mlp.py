"""Step 4: the MLP matches Hugging Face's with the same random weights."""

import json
from pathlib import Path

import torch
from transformers import Qwen3Config as HFConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP as HFMLP

from minillm.config import Qwen3Config
from minillm.models.qwen3 import Qwen3MLP

CONFIG_PATH = Path(__file__).parent / "fixtures" / "qwen3-0.6b-config.json"


def test_mlp_matches_hugging_face():
    torch.manual_seed(0)
    ours = Qwen3MLP(Qwen3Config.from_file(CONFIG_PATH))
    theirs = HFMLP(HFConfig(**json.loads(CONFIG_PATH.read_text())))
    theirs.load_state_dict(ours.state_dict())  # fails if a name or shape differs

    x = torch.randn(2, 5, 1024)
    torch.testing.assert_close(ours(x), theirs(x))
