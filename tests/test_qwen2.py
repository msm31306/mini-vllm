"""Qwen2 support: Llama + q/k/v bias. Same checks as test_model.py, plus loading rules."""

import json

import pytest
import torch
from safetensors.torch import save_file

from minivllm.engine import LLMEngine, stop_token_ids
from minivllm.kv_cache import PagedKVCache
from minivllm.model import LlamaConfig, LlamaModel, load_model
from minivllm.scheduler import SCHEDULERS
from tests.conftest import QWEN_TINY, TINY


def make_cache(model, num_blocks=64, block_size=4):
    return PagedKVCache.for_model(model.cfg, num_blocks, block_size, "cpu", torch.float32)


def hf_last_logits(hf, ids):
    with torch.no_grad():
        return hf(torch.tensor([ids])).logits[0, -1]


def test_config_detects_qwen2(hf_and_ours_qwen2):
    _, ours = hf_and_ours_qwen2
    assert ours.cfg.attention_bias
    assert ours.cfg.tie_word_embeddings
    assert ours.cfg.rope_theta == 1_000_000.0
    assert ours.layers[0].self_attn.o_proj.bias is None  # only q/k/v have a bias
    assert ours.lm_head.weight is ours.embed_tokens.weight


def test_llama_config_has_no_bias():
    assert not LlamaConfig.from_dict({**TINY, "model_type": "llama"}).attention_bias


def test_sliding_window_is_rejected():
    with pytest.raises(ValueError, match="sliding window"):
        LlamaConfig.from_dict({**QWEN_TINY, "model_type": "qwen2", "use_sliding_window": True})


def test_prefill_and_decode_match_huggingface(hf_and_ours_qwen2):
    hf, ours = hf_and_ours_qwen2
    ids = [5, 17, 3, 99, 42, 7, 8, 1, 64]
    cache = make_cache(ours)
    table = []
    cache.ensure_capacity(table, len(ids))
    logits = ours(cache, cache.build_layout([ids], [0], [table]))[0]
    torch.testing.assert_close(logits, hf_last_logits(hf, ids), atol=1e-4, rtol=1e-4)
    for tok in [11, 12, 13, 14, 15, 16, 17]:
        cache.ensure_capacity(table, len(ids) + 1)
        logits = ours(cache, cache.build_layout([[tok]], [len(ids)], [table]))[0]
        ids.append(tok)
        torch.testing.assert_close(logits, hf_last_logits(hf, ids), atol=1e-4, rtol=1e-4)


def test_batched_rows_match_huggingface(hf_and_ours_qwen2):
    hf, ours = hf_and_ours_qwen2
    prompts = [[1, 2, 3, 4, 5, 6, 7], [9], [20, 21, 22, 23]]
    cache = make_cache(ours)
    tables = []
    for p in prompts:
        t = []
        cache.ensure_capacity(t, len(p))
        tables.append(t)
    logits = ours(cache, cache.build_layout(prompts, [0, 0, 0], tables))
    for i, p in enumerate(prompts):
        torch.testing.assert_close(logits[i], hf_last_logits(hf, p), atol=1e-4, rtol=1e-4)


def _save_checkpoint(tmp_path, hf, model_type):
    cfg = hf.config.to_dict()
    cfg["model_type"] = model_type
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    state = {k: v.contiguous() for k, v in hf.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(tmp_path / "model.safetensors"))


def test_load_model_from_checkpoint(tmp_path, hf_and_ours_qwen2):
    hf, _ = hf_and_ours_qwen2
    _save_checkpoint(tmp_path, hf, "qwen2")
    model = load_model(tmp_path, "cpu", torch.float32)
    ids = [3, 1, 4, 1, 5, 9, 2, 6]
    cache = make_cache(model)
    table = []
    cache.ensure_capacity(table, len(ids))
    logits = model(cache, cache.build_layout([ids], [0], [table]))[0]
    torch.testing.assert_close(logits, hf_last_logits(hf, ids), atol=1e-4, rtol=1e-4)


def test_unknown_weights_fail_loudly(tmp_path, hf_and_ours_qwen2):
    """If the q/k/v biases were not detected, loading must fail, not silently drop them."""
    hf, _ = hf_and_ours_qwen2
    _save_checkpoint(tmp_path, hf, "llama")  # wrong type: our model would have no bias
    with pytest.raises(ValueError, match="does not use"):
        load_model(tmp_path, "cpu", torch.float32)


def test_stop_token_ids_reads_generation_config(tmp_path):
    class Tok:
        eos_token_id = 151645
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}))
    assert stop_token_ids(tmp_path, Tok()) == {151645, 151643}


def test_engine_stops_on_any_stop_token_and_caps_length(tiny_model):
    cache = PagedKVCache.for_model(tiny_model.cfg, 64, 4, "cpu", torch.float32)
    sched = SCHEDULERS["continuous"](cache, 4)
    engine = LLMEngine(tiny_model, cache, sched, eos_token_id=[7, 9], max_model_len=100)
    assert engine.max_model_len == 100 and sched.max_model_len == 100
    assert engine.eos_token_id == {7, 9}
    big = LLMEngine(tiny_model, cache, sched, eos_token_id=None, max_model_len=10**6)
    assert big.max_model_len == tiny_model.cfg.max_position_embeddings
