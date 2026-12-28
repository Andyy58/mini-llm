"""Convert between text and token IDs."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer as FileTokenizer


class Tokenizer:
    def __init__(self, folder: Path):
        self._tokenizer = FileTokenizer.from_file(str(folder / "tokenizer.json"))

        # Generation stops at any of these. config.json lists only one of the two.
        settings = json.loads((folder / "generation_config.json").read_text())
        self.end_ids = set(settings["eos_token_id"])

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        """Return the text for these IDs, leaving out markers such as <|im_end|>."""
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def stream(self, ids: Iterable[int]) -> Iterator[str]:
        """Yield text as IDs arrive, holding back characters that aren't complete."""
        pending: list[int] = []  # tokens whose text hasn't been shown yet
        for token_id in ids:
            pending.append(token_id)
            text = self.decode(pending)
            # A character can span several tokens. Until its last one arrives, the
            # decoded text ends in the placeholder "\ufffd", so wait for more.
            if not text.endswith("\ufffd"):
                yield text
                pending = []

        if pending:  # nothing more is coming, so show what was held back
            yield self.decode(pending)

    def chat_prompt(self, message: str, thinking: bool = True) -> str:
        """Wrap one user message in the format Qwen3 was trained to reply to."""
        prompt = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
        if not thinking:
            prompt += "<think>\n\n</think>\n\n"  # looks like thinking already happened
        return prompt
