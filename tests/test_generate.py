"""Step 6: the greedy generation loop."""

import torch
from test_model import TINY, tiny_model
from transformers import Qwen3Config as HFConfig
from transformers import Qwen3ForCausalLM

from minillm.generate import generate

PROMPT = [3, 14, 15, 9]


def test_greedy_output_matches_hugging_face():
    ours = tiny_model()
    theirs = Qwen3ForCausalLM(HFConfig(**TINY, attn_implementation="sdpa")).eval()
    theirs.load_state_dict(
        {
            name if name.startswith("lm_head") else f"model.{name}": weight
            for name, weight in ours.state_dict().items()
        }
    )

    expected = theirs.generate(
        torch.tensor([PROMPT]),
        max_new_tokens=8,
        do_sample=False,
        pad_token_id=0,
    )[0, len(PROMPT) :]

    assert list(generate(ours, PROMPT, end_ids=[], max_new_tokens=8)) == expected.tolist()


def test_stops_at_length_limit():
    assert len(list(generate(tiny_model(), PROMPT, end_ids=[], max_new_tokens=5))) == 5
    assert list(generate(tiny_model(), PROMPT, end_ids=[], max_new_tokens=0)) == []


def test_stops_on_either_end_token():
    model = tiny_model()
    full = list(generate(model, PROMPT, end_ids=[], max_new_tokens=6))

    first, second = list(dict.fromkeys(full))[1:3]  # two different tokens
    for end_ids, stop_id in (([first, second], first), ([-1, second], second)):
        out = list(generate(model, PROMPT, end_ids=end_ids, max_new_tokens=6))
        assert out == full[: full.index(stop_id) + 1]


def test_leaves_prompt_unchanged():
    prompt = list(PROMPT)
    list(generate(tiny_model(), prompt, end_ids=[], max_new_tokens=3))
    assert prompt == PROMPT
