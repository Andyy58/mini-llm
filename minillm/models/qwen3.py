"""The Qwen3 model and its config."""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from minillm.cache import LayerCache
from minillm.layers import RMSNorm, apply_rope, attention, rope_cos_sin

ARCHITECTURE = "Qwen3ForCausalLM"

# Settings that would change the model's math, with the only value we implement.
# Any other value would run without errors but give wrong output, so we reject it.
# A setting that is absent from config.json counts as supported.
SUPPORTED_VALUES = {
    "hidden_act": "silu",
    "rope_scaling": None,
    "use_sliding_window": False,
    "quantization_config": None,
}


@dataclass(frozen=True)
class Qwen3Config:
    """The settings our Qwen3 code uses. Field names match config.json."""

    attention_bias: bool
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
    torch_dtype: str  # the number format the weights were published in

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple "
                f"of num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.torch_dtype not in ("bfloat16", "float32"):
            raise ValueError(
                f"Unsupported torch_dtype {self.torch_dtype!r}; expected bfloat16 or float32"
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


class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

        # Projections
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.head_dim * self.num_heads,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.head_dim * self.num_kv_heads,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.head_dim * self.num_kv_heads,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.head_dim * self.num_heads,
            config.hidden_size,
            bias=config.attention_bias,
        )

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor | None = None,
        cache: LayerCache | None = None,
    ) -> Tensor:
        batch, tokens, _ = x.shape

        q = (
            self.q_proj(x)
            .view(batch, tokens, self.num_heads, self.head_dim)
            .transpose(-3, -2)
        )
        k = (
            self.k_proj(x)
            .view(batch, tokens, self.num_kv_heads, self.head_dim)
            .transpose(-3, -2)
        )
        v = (
            self.v_proj(x)
            .view(batch, tokens, self.num_kv_heads, self.head_dim)
            .transpose(-3, -2)
        )

        # Normalize q and k
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Fill K and V from cache
        if cache is not None:
            k, v = cache.update(k, v)

        out = (
            attention(q, k, v, mask)
            .transpose(-3, -2)
            .reshape(batch, tokens, self.num_heads * self.head_dim)
        )

        return self.o_proj(out)


class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Block(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        mask: Tensor | None,
        cache: LayerCache | None = None,
    ) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3Block(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.embed_tokens.weight = self.lm_head.weight

    def new_cache(self, capacity: int) -> list[LayerCache]:
        """Return an empty cache for each layer, with room for this many tokens."""
        weight = self.embed_tokens.weight
        return [
            LayerCache(
                self.num_kv_heads, self.head_dim, capacity, weight.device, weight.dtype
            )
            for _ in range(len(self.layers))
        ]

    def forward(
        self,
        token_ids: Tensor,
        caches: list[LayerCache] | None = None,
        logits_to_keep: int = 0,
    ) -> Tensor:
        """Return next-token scores for the last logits_to_keep tokens, or all if 0.
        token_ids: [1, tokens]
        returns:   [1, kept_tokens, vocab]
        """
        _, tokens = token_ids.shape
        device = token_ids.device

        start = 0
        if caches is not None:
            if len(caches) != len(self.layers):
                raise ValueError(
                    f"Expected {len(self.layers)} caches, one per layer; got {len(caches)}"
                )
            start = caches[0].length

        mask = torch.ones(tokens, start + tokens, dtype=torch.bool, device=device).tril(
            diagonal=start
        )
        positions = torch.arange(start, start + tokens, device=device)
        cos, sin = rope_cos_sin(positions, self.head_dim, self.rope_theta)

        x = self.embed_tokens(token_ids)

        for layer, cache in zip(self.layers, caches or [None] * len(self.layers)):
            x = layer(x, cos, sin, mask, cache)

        # Scoring the whole vocabulary is expensive, so skip rows nobody asked for.
        # With 0, the slice is x[:, 0:], which keeps every row.
        return self.lm_head(self.norm(x[:, -logits_to_keep:]))
