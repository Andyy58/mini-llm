"""Step 1: read config.json, and refuse models our code would run incorrectly."""

import json
from pathlib import Path

import pytest

from minillm.config import GenerationConfig
from minillm.models.qwen3 import Qwen3Config

# Exact copies of Qwen3-0.6B's published files.
FIXTURES = Path(__file__).parent / "fixtures"
CONFIG_PATH = FIXTURES / "qwen3-0.6b-config.json"
GENERATION_CONFIG_PATH = FIXTURES / "qwen3-0.6b-generation-config.json"


@pytest.fixture
def raw() -> dict:
    """The real settings as a dict, so each test can change one thing."""
    return json.loads(CONFIG_PATH.read_text())


def test_loads_the_real_config():
    assert Qwen3Config.from_file(CONFIG_PATH) == Qwen3Config(
        attention_bias=False,
        vocab_size=151936,
        hidden_size=1024,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=3072,
        max_position_embeddings=40960,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000,
        tie_word_embeddings=True,
        torch_dtype="bfloat16",
    )


def test_head_dim_is_read_not_computed():
    config = Qwen3Config.from_file(CONFIG_PATH)
    assert config.head_dim == 128
    assert config.hidden_size // config.num_attention_heads == 64  # the wrong answer


def test_reads_attention_bias(raw):
    raw["attention_bias"] = True
    assert Qwen3Config.from_dict(raw).attention_bias is True


def test_rejects_another_architecture(raw):
    raw["architectures"] = ["LlamaForCausalLM"]
    with pytest.raises(ValueError, match="LlamaForCausalLM"):
        Qwen3Config.from_dict(raw)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("hidden_act", "gelu"),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("use_sliding_window", True),
        ("quantization_config", {"bits": 4}),
    ],
)
def test_rejects_unsupported_settings(raw, setting, value):
    raw[setting] = value
    with pytest.raises(ValueError, match=setting):
        Qwen3Config.from_dict(raw)


def test_names_a_missing_setting(raw):
    del raw["head_dim"]
    with pytest.raises(ValueError, match="head_dim"):
        Qwen3Config.from_dict(raw)


def test_rejects_heads_that_cannot_be_shared_evenly(raw):
    raw["num_key_value_heads"] = 5
    with pytest.raises(ValueError, match="num_key_value_heads"):
        Qwen3Config.from_dict(raw)


def test_loads_the_real_generation_config():
    assert GenerationConfig.from_file(GENERATION_CONFIG_PATH) == GenerationConfig(
        end_ids=frozenset({151645, 151643}),  # <|im_end|> and <|endoftext|>
        temp=0.6,
        k=20,
        p=0.95,
    )


def test_rejects_an_unsupported_dtype(raw):
    raw["torch_dtype"] = "int8"
    with pytest.raises(ValueError, match="torch_dtype"):
        Qwen3Config.from_dict(raw)
