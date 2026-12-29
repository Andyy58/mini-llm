"""Steps 6 and 7: the generation loop, greedy and sampled."""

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


def test_sampling_settings_reach_the_sampler():
    model = tiny_model()

    def run(**settings) -> list[int]:
        generator = torch.Generator().manual_seed(0)
        return list(
            generate(model, PROMPT, [], 20, temp=2.0, generator=generator, **settings)
        )

    greedy = list(generate(model, PROMPT, end_ids=[], max_new_tokens=20))
    varied = run(k=50, p=1.0)
    assert varied == run(k=50, p=1.0)  # same seed, same tokens
    assert varied != greedy
    assert run(k=1, p=1.0) == greedy  # only the most likely token is left
    assert run(k=50, p=1e-6) == greedy


def test_cache_gives_the_same_tokens_from_one_token_at_a_time():
    model = tiny_model()
    sizes = []  # how many tokens the model was given on each pass
    model.register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[1]))

    cached = list(generate(model, PROMPT, end_ids=[], max_new_tokens=5))
    assert sizes == [4, 1, 1, 1, 1]  # the whole prompt, then only the new token

    sizes.clear()
    assert cached == list(generate(model, PROMPT, [], 5, use_cache=False))
    assert sizes == [4, 5, 6, 7, 8]


def test_asks_the_model_for_only_the_last_logits():
    model = tiny_model()
    rows = []  # how many positions the model scored on each pass
    model.register_forward_hook(lambda _, args, logits: rows.append(logits.shape[1]))

    list(generate(model, PROMPT, end_ids=[], max_new_tokens=3))
    assert rows == [1, 1, 1]
