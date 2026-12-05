"""A Llama-architecture transformer written from scratch in plain PyTorch.

Works with Llama-style checkpoints on the Hugging Face Hub (TinyLlama,
Llama 2/3, ...) and Qwen2/Qwen2.5, which only adds a bias to q/k/v. Only the weights are borrowed from Hugging Face; the forward
pass, rotary embeddings, grouped-query attention and the KV cache are ours.

The forward pass reads and writes a paged KV cache (see kv_cache.py), so the
same code handles a batched prefill of several prompts and a batched decode
step for many running sequences.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from minivllm.kv_cache import BatchLayout, PagedKVCache


@dataclass
class LlamaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    tie_word_embeddings: bool = False
    attention_bias: bool = False  # bias on q/k/v (Qwen2 has it, Llama does not)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, d: dict) -> LlamaConfig:
        d = dict(d)
        if "rope_theta" not in d and "rope_parameters" in d:  # newer transformers configs
            d["rope_theta"] = d["rope_parameters"]["rope_theta"]
        if (d.get("rope_scaling") or {}).get("rope_type", "default") != "default":
            raise ValueError("rope scaling is not implemented")
        if d.get("model_type") == "qwen2":
            # Qwen2 = Llama + a bias on the q/k/v projections. Its config.json has
            # no attention_bias key, so the model type is the only signal.
            d["attention_bias"] = True
            if d.get("use_sliding_window"):
                raise ValueError("sliding window attention is not implemented")
        if d.get("mlp_bias"):
            raise ValueError("MLP bias is not implemented")
        names = cls.__dataclass_fields__.keys()
        return cls(**{k: d[k] for k in names if k in d})


def rope_tables(cfg: LlamaConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of every (position, frequency) pair, as in the original Llama code."""
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
    freqs = torch.outer(torch.arange(cfg.max_position_embeddings).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: LlamaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.group = self.n_heads // self.n_kv_heads
        bias = cfg.attention_bias
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, cache: PagedKVCache, layout: BatchLayout):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        # Rotary position embeddings: each token is rotated by its own position.
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        # 1. Store the new keys/values in the cache.
        # 2. Read back every key/value of each sequence (old + new), shape [B, L, Hkv, D].
        cache.write(self.layer_idx, layout, k, v)
        k_all, v_all = cache.read(self.layer_idx, layout)

        # Grouped-query attention without copying K/V 8 times: fold the query
        # heads that share a K/V head into the "query length" dimension.
        L = k_all.shape[1]
        q = q.transpose(1, 2).reshape(B, self.n_kv_heads, self.group * T, self.head_dim)
        k_all = k_all.transpose(1, 2)  # [B, Hkv, L, D]
        v_all = v_all.transpose(1, 2)
        mask = layout.attn_mask[:, :, None].expand(B, 1, self.group, T, L)
        mask = mask.reshape(B, 1, self.group * T, L)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        out = out.reshape(B, self.n_heads, T, self.head_dim).transpose(1, 2)
        return self.o_proj(out.reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: LlamaConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, cache, layout):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layout)
        return x + self.mlp(self.post_attention_layernorm(x))


class LlamaModel(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = rope_tables(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @torch.inference_mode()
    def forward(self, cache: PagedKVCache, layout: BatchLayout) -> torch.Tensor:
        """Run new tokens through the model. Returns logits of each row's last real token: [B, vocab]."""
        x = self.embed_tokens(layout.input_ids)  # [B, T, H]
        cos = self.rope_cos[layout.positions].to(x.dtype)[:, :, None, :]  # [B, T, 1, D]
        sin = self.rope_sin[layout.positions].to(x.dtype)[:, :, None, :]
        for layer in self.layers:
            x = layer(x, cos, sin, cache, layout)
        rows = torch.arange(x.shape[0], device=x.device)
        last = self.norm(x[rows, layout.last_index])  # only the tokens we sample from
        return self.lm_head(last).float()


def load_model(path: str | Path, device: str, dtype: torch.dtype) -> LlamaModel:
    """Build the model from a local Hugging Face snapshot (config.json + *.safetensors)."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = LlamaConfig.from_dict(json.loads((path / "config.json").read_text()))
    with torch.device("meta"):
        model = LlamaModel(cfg)
    state = {}
    for f in sorted(path.glob("*.safetensors")):
        state.update(load_file(f))
    state = {k.removeprefix("model."): v.to(dtype) for k, v in state.items() if "rotary_emb" not in k}
    if cfg.tie_word_embeddings:
        state.setdefault("lm_head.weight", state["embed_tokens.weight"])
    result = model.load_state_dict(state, strict=False, assign=True)
    # A weight we don't know where to put means the architecture is wrong
    # (e.g. q/k/v biases of a model type we didn't detect). Never drop it silently.
    if result.unexpected_keys:
        raise ValueError(f"checkpoint has weights this model does not use: {result.unexpected_keys[:5]}")
    # Buffers created on the meta device hold no data: rebuild them.
    model.rope_cos, model.rope_sin = rope_tables(cfg)
    missing = [n for n, p in model.named_parameters() if p.is_meta]
    if missing:
        raise ValueError(f"checkpoint is missing weights: {missing[:5]}")
    return model.to(device).eval()
