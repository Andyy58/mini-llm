"""Step 7: temperature, top-k and top-p keep the right tokens."""

import pytest
import torch
from transformers import (
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from minillm.sampler import likely_tokens, sample

# Token 2 is the most likely, then 0, 4, 1, 3. log() turns probabilities into logits.
LOGITS = torch.tensor([0.2, 0.1, 0.5, 0.08, 0.12]).log()


def test_temperature_changes_the_gaps():
    # Dividing logits by 0.5 squares the probabilities: 0.8 : 0.2 becomes 0.64 : 0.04.
    logits = torch.tensor([0.8, 0.2]).log()
    _, probs = likely_tokens(logits, temp=0.5, k=2, p=1.0)
    torch.testing.assert_close(probs, torch.tensor([0.64, 0.04]) / 0.68)


def test_top_k_keeps_the_k_most_likely():
    ids, probs = likely_tokens(LOGITS, temp=1.0, k=3, p=1.0)
    assert ids.tolist() == [2, 0, 4]
    torch.testing.assert_close(probs, torch.tensor([0.5, 0.2, 0.12]) / 0.82)


@pytest.mark.parametrize(
    "top_p, kept",
    [
        (0.4, [2]),  # the first token is enough by itself
        (0.6, [2, 0]),  # 0.5 falls short, so the token that crosses 0.6 stays
        (0.75, [2, 0, 4]),
        (1.0, [2, 0, 4, 1, 3]),
    ],
)
def test_top_p_keeps_tokens_until_the_total_reaches_p(top_p, kept):
    ids, probs = likely_tokens(LOGITS, temp=1.0, k=5, p=top_p)
    assert ids[probs > 0].tolist() == kept


@pytest.mark.parametrize(
    "temperature, top_k, top_p", [(0.6, 20, 0.95), (1.0, 50, 0.5), (1.5, 1000, 0.9)]
)
def test_kept_tokens_match_hugging_face(temperature, top_k, top_p):
    torch.manual_seed(0)
    logits = torch.randn(1000) * 3

    ids, probs = likely_tokens(logits, temperature, top_k, top_p)
    ours = torch.zeros(1000)
    ours[ids] = probs / probs.sum()

    warpers = LogitsProcessorList(
        [
            TemperatureLogitsWarper(temperature),
            TopKLogitsWarper(top_k),
            TopPLogitsWarper(top_p),
        ]
    )
    theirs = warpers(None, logits[None])[0].softmax(dim=-1)
    torch.testing.assert_close(ours, theirs)


def test_sample_picks_each_token_as_often_as_its_probability():
    generator = torch.Generator().manual_seed(0)
    picks = [sample(LOGITS, 1.0, 2, 1.0, generator) for _ in range(2000)]

    assert set(picks) == {2, 0}
    assert picks.count(2) / 2000 == pytest.approx(0.5 / 0.7, abs=0.04)


def test_temperature_zero_is_greedy():
    assert sample(LOGITS, temp=0, k=5, p=1.0) == 2


def test_same_seed_gives_the_same_tokens():
    def run(seed: int) -> list[int]:
        generator = torch.Generator().manual_seed(seed)
        return [sample(LOGITS, 1.0, 5, 1.0, generator) for _ in range(20)]

    assert run(0) == run(0)
    assert run(0) != run(1)


@pytest.mark.parametrize(
    "temperature, top_k, top_p", [(-1.0, 5, 1.0), (1.0, 0, 1.0), (1.0, 5, 0.0), (1.0, 5, 1.1)]
)
def test_rejects_invalid_settings(temperature, top_k, top_p):
    with pytest.raises(ValueError):
        sample(LOGITS, temperature, top_k, top_p)


def test_bfloat16_logits_are_sampled_in_float32():
    torch.manual_seed(0)
    logits = (torch.randn(1000) * 3).bfloat16()

    ids, probs = likely_tokens(logits, temp=0.6, k=20, p=0.95)
    _, expected = likely_tokens(logits.float(), temp=0.6, k=20, p=0.95)

    assert probs.dtype == torch.float32
    assert torch.equal(probs, expected)
