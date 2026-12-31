"""Steps 5 and 8: the real Qwen3-0.6B matches Hugging Face's, with and without a cache.

Skipped by default. Run with: pytest -m real_model
"""

import copy

import pytest
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

from minillm.generate import generate
from minillm.loader import download, load_model

pytestmark = pytest.mark.real_model

PROMPTS = [
    "The cat sat",
    "def add(a, b):\n    return",
    "法国的首都是",  # "The capital of France is"
    "The quick brown fox jumps over the lazy dog. " * 20,
]


@pytest.fixture(scope="module")
def folder():
    return download()


@pytest.fixture(scope="module")
def ours(folder):
    return load_model(folder, dtype=torch.float32)


@pytest.fixture(scope="module")
def theirs(folder):
    return Qwen3ForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()


@pytest.fixture(scope="module")
def tokenizer(folder):
    return Tokenizer.from_file(str(folder / "tokenizer.json"))


def test_all_311_tensors_are_accounted_for(folder, ours):
    with safe_open(folder / "model.safetensors", framework="pt") as file:
        assert len(file.keys()) == 311
        # Skipping lm_head is only safe because it is an exact copy.
        lm_head = file.get_tensor("lm_head.weight")
        assert torch.equal(lm_head, file.get_tensor("model.embed_tokens.weight"))

    assert len(list(ours.parameters())) == 310


@pytest.mark.parametrize("prompt", PROMPTS)
@torch.no_grad()
def test_logits_match_hugging_face(ours, theirs, tokenizer, prompt):
    token_ids = torch.tensor([tokenizer.encode(prompt).ids])
    torch.testing.assert_close(
        ours(token_ids), theirs(token_ids).logits, atol=1e-3, rtol=0
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
@torch.no_grad()
def test_gpu_logits_match_cpu(ours, tokenizer):
    on_gpu = copy.deepcopy(ours).to("mps")
    for prompt in PROMPTS:
        token_ids = torch.tensor([tokenizer.encode(prompt).ids])
        torch.testing.assert_close(
            on_gpu(token_ids.to("mps")).cpu(), ours(token_ids), atol=1e-3, rtol=0
        )


def test_greedy_output_is_the_same_with_and_without_the_cache(ours, tokenizer):
    prompt = tokenizer.encode("The capital of France is").ids
    cached = list(generate(ours, prompt, end_ids=[], max_new_tokens=30))
    assert cached == list(generate(ours, prompt, [], 30, use_cache=False))


@torch.no_grad()
def test_bfloat16_logits_are_close_to_hugging_face(folder, tokenizer):
    ours = load_model(folder)  # bfloat16, from config.json
    theirs = Qwen3ForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).eval()

    for prompt in PROMPTS:
        token_ids = torch.tensor([tokenizer.encode(prompt).ids])
        gap = ours(token_ids).float() - theirs(token_ids).logits.float()
        # Rounding differs from step to step, so single scores can be over 2 apart.
        # The average was at most 0.08, about the same as bfloat16 against float32.
        assert gap.abs().mean() < 0.15
