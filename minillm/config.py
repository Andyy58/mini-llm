"""Read a model's config.json into typed settings."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

ARCHITECTURE = "Qwen3ForCausalLM"

# Settings that would change the model's math, with the only value we implement.
# Any other value would run without errors but give wrong output, so we reject it.
# A setting that is absent from config.json counts as supported.
SUPPORTED_VALUES = {
    "attention_bias": False,
    "hidden_act": "silu",
    "rope_scaling": None,
    "use_sliding_window": False,
    "quantization_config": None,
}


@dataclass(frozen=True)
class Qwen3Config:
    """The settings our Qwen3 code uses. Field names match config.json."""

    vocab_size: int
    hidden_size: int  # numbers in each token's vector
    num_hidden_layers: int
    num_attention_heads: int  # query heads
    num_key_value_heads: int  # K/V heads, each shared by several query heads
    head_dim: int  # numbers per head; not always hidden_size / num_attention_heads
    intermediate_size: int  # width inside the MLP
    max_position_embeddings: int  # longest supported sequence
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool  # reuse the embedding table as the output table

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple "
                f"of num_key_value_heads ({self.num_key_value_heads})"
            )

    @classmethod
    def from_file(cls, path: str | Path) -> "Qwen3Config":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Qwen3Config":
        if raw.get("architectures") != [ARCHITECTURE]:
            raise ValueError(
                f"Unsupported architecture {raw.get('architectures')}; "
                f"expected {ARCHITECTURE}"
            )

        for name, supported in SUPPORTED_VALUES.items():
            value = raw.get(name, supported)
            if value != supported:
                raise ValueError(
                    f"Unsupported setting {name}={value!r}; only {supported!r} is supported"
                )

        names = [field.name for field in fields(cls)]
        missing = [name for name in names if name not in raw]
        if missing:
            raise ValueError(f"config.json is missing: {', '.join(missing)}")

        return cls(**{name: raw[name] for name in names})
