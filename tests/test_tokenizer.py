"""Step 6: text <-> token IDs, and the chat format Qwen was trained on."""

import pytest
from transformers import PreTrainedTokenizerFast

from minillm.loader import download
from minillm.tokenizer import Tokenizer

pytestmark = pytest.mark.real_model  # needs the downloaded tokenizer.json

TEXTS = ["The cat sat", "def add(a, b):\n    return a + b", "法国的首都是巴黎", "🎉 naïve café"]


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer(download())


@pytest.mark.parametrize("text", TEXTS)
def test_round_trip_and_hugging_face_ids(tokenizer, text):
    theirs = PreTrainedTokenizerFast(tokenizer_file=str(download() / "tokenizer.json"))

    ids = tokenizer.encode(text)
    assert ids == theirs.encode(text)
    assert tokenizer.decode(ids) == text


def test_reads_both_end_tokens(tokenizer):
    assert tokenizer.end_ids == {151645, 151643}  # <|im_end|> and <|endoftext|>


def test_decode_leaves_out_special_tokens(tokenizer):
    assert tokenizer.decode([*tokenizer.encode("Hi"), 151645]) == "Hi"


# Expected text rendered from the chat template in Qwen3-0.6B's tokenizer_config.json.
CHAT = "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n"


def test_chat_prompt_matches_the_published_template(tokenizer):
    assert tokenizer.chat_prompt("Hi there") == CHAT
    assert (
        tokenizer.chat_prompt("Hi there", thinking=False)
        == CHAT + "<think>\n\n</think>\n\n"
    )


def test_chat_markers_are_single_tokens(tokenizer):
    ids = tokenizer.encode(tokenizer.chat_prompt("Hi there"))
    assert ids[0] == 151644  # <|im_start|>
    assert ids.count(151645) == 1  # <|im_end|>


@pytest.mark.parametrize("text", [*TEXTS, "👩‍🚀 龘"])
def test_stream_never_shows_half_a_character(tokenizer, text):
    pieces = list(tokenizer.stream(tokenizer.encode(text)))
    assert "".join(pieces) == text
    assert not any("\ufffd" in piece for piece in pieces)


def test_stream_yields_text_before_the_tokens_run_out(tokenizer):
    ids = iter(tokenizer.encode("The cat sat"))
    assert next(tokenizer.stream(ids)) == "The"
    assert len(list(ids)) == 2  # " cat" and " sat" haven't been read yet


def test_stream_shows_what_is_left_if_it_ends_mid_character(tokenizer):
    half = tokenizer.encode("龘")[:1]  # the first of its several tokens
    assert "".join(tokenizer.stream(half)) == "\ufffd"
