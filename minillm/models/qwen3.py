"""The Qwen3 model."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from minillm.config import Qwen3Config
from minillm.layers import RMSNorm, apply_rope, attention, rope_cos_sin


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
        self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor | None = None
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
        self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor | None
    ) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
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

    def forward(self, token_ids: Tensor) -> Tensor:
        _, tokens = token_ids.shape
        device = token_ids.device

        mask = torch.ones(tokens, tokens, dtype=torch.bool, device=device).tril()
        positions = torch.arange(tokens, device=device)
        cos, sin = rope_cos_sin(positions, self.head_dim, self.rope_theta)

        x = self.embed_tokens(token_ids)

        for layer in self.layers:
            x = layer(x, cos, sin, mask)

        return self.lm_head(self.norm(x))
