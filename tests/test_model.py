"""Step 4: a tiny full model matches Hugging Face's with the same random weights."""

import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config as HFConfig
from transformers import Qwen3ForCausalLM

from minillm.models.qwen3 import Qwen3Config, Qwen3Model

CONFIG_PATH = Path(__file__).parent / "fixtures" / "qwen3-0.6b-config.json"

# Qwen3-0.6B's config, shrunk so the tests run quickly.
TINY = json.loads(CONFIG_PATH.read_text()) | {
    "vocab_size": 50,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 64,
    "bos_token_id": None,
    "eos_token_id": None,
}


def tiny_model(tied: bool = True) -> Qwen3Model:
    """A tiny model with random weights, the same on every run."""
    torch.manual_seed(0)
    model = Qwen3Model(Qwen3Config.from_dict(TINY | {"tie_word_embeddings": tied}))
    # Norm weights all start at 1, which would hide a mix-up, so randomize them.
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "norm" in name:
                weight.copy_(torch.rand_like(weight) + 0.5)
    return model


@pytest.mark.parametrize("tied", [True, False])
def test_logits_match_hugging_face(tied):
    ours = tiny_model(tied)
    config = HFConfig(**TINY | {"tie_word_embeddings": tied}, attn_implementation="sdpa")
    theirs = Qwen3ForCausalLM(config)

    # Hugging Face puts "model." before every name except lm_head's.
    weights = {
        name if name.startswith("lm_head") else f"model.{name}": weight
        for name, weight in ours.state_dict().items()
    }
    theirs.load_state_dict(weights)

    token_ids = torch.randint(0, 50, (1, 6))
    logits = ours(token_ids)

    assert logits.shape == (1, 6, 50)  # one score per vocabulary entry for each token
    torch.testing.assert_close(logits, theirs(token_ids).logits)


def test_embedding_and_output_tables_are_shared_only_when_tied():
    tied, untied = tiny_model(tied=True), tiny_model(tied=False)

    assert tied.lm_head.weight is tied.embed_tokens.weight
    assert untied.lm_head.weight is not untied.embed_tokens.weight


def test_earlier_logits_ignore_later_tokens():
    model = tiny_model()
    before = model(torch.tensor([[1, 2, 3, 4]]))
    after = model(torch.tensor([[1, 2, 3, 9]]))  # change only the last token

    torch.testing.assert_close(after[:, :3], before[:, :3])
    assert not torch.allclose(after[:, 3], before[:, 3])


@pytest.mark.parametrize(
    "sizes",
    [
        [1, 1, 1, 1, 1, 1],  # one token at a time
        [3, 1, 1, 1],  # prefill, then decode
        [3, 2, 1],  # several new tokens after some are cached
    ],
)
def test_cached_logits_match_uncached(sizes):
    model = tiny_model()
    token_ids = torch.tensor([[3, 14, 15, 9, 2, 7]])

    caches = model.new_cache(capacity=6)
    parts = [model(part, caches) for part in token_ids.split(sizes, dim=1)]

    torch.testing.assert_close(torch.cat(parts, dim=1), model(token_ids))


def test_rejects_the_wrong_number_of_caches():
    model = tiny_model()
    with pytest.raises(ValueError, match="Expected 2 caches"):
        model(torch.tensor([[1]]), model.new_cache(capacity=1)[:1])


@pytest.mark.parametrize("keep", [1, 3])
def test_logits_to_keep_returns_only_the_last_rows(keep):
    model = tiny_model()
    token_ids = torch.tensor([[3, 14, 15, 9, 2, 7]])

    logits = model(token_ids, logits_to_keep=keep)

    assert logits.shape == (1, keep, 50)
    torch.testing.assert_close(logits, model(token_ids)[:, -keep:])


def test_bfloat16_is_used_all_the_way_through():
    model = tiny_model().to(torch.bfloat16)
    token_ids = torch.tensor([[3, 14, 15, 9, 2, 7]])
    caches = model.new_cache(capacity=6)

    logits = model(token_ids, caches)

    # A stray float32 would undo the memory savings
    assert logits.dtype == torch.bfloat16
    assert {weight.dtype for weight in model.parameters()} == {torch.bfloat16}
    assert {t.dtype for cache in caches for t in (cache.k, cache.v)} == {torch.bfloat16}
