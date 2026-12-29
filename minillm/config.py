"""Read a model's generation_config.json into typed settings."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenerationConfig:
    """The model's recommended settings for generating text."""

    end_ids: frozenset[int]  # stop at any of these; config.json lists only one
    temp: float
    k: int
    p: float

    @classmethod
    def from_file(cls, path: str | Path) -> "GenerationConfig":
        raw = json.loads(Path(path).read_text())
        return cls(
            end_ids=frozenset(raw["eos_token_id"]),
            temp=raw["temperature"],
            k=raw["top_k"],
            p=raw["top_p"],
        )
