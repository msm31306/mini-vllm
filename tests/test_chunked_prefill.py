"""Chunked prefill: same tokens out, and running sequences keep decoding during a long prompt."""

import pytest
import torch

from minivllm import engine as engine_mod
from minivllm.engine import LLMEngine
from minivllm.kv_cache import PagedKVCache
from minivllm.scheduler import SCHEDULERS
from minivllm.sequence import SamplingParams, Sequence

LONG = [1] + [(7 * i) % 120 + 3 for i in range(150)]  # 151-token prompt
WORK = [([1, 5, 9], 12), (LONG, 10), ([1, 2, 3, 4, 5, 6, 7], 9), (LONG[:60], 6), ([1, 40], 15)]


def make(model, chunk_size=0, scheduler="continuous", num_blocks=256, block_size=4, max_batch_size=8):
    cache = PagedKVCache.for_model(model.cfg, num_blocks, block_size, "cpu", torch.float32)
    kw = {"chunk_size": chunk_size} if chunk_size else {}
    return LLMEngine(model, cache, SCHEDULERS[scheduler](cache, max_batch_size, **kw), eos_token_id=None)


def run(engine, items):
    seqs = [Sequence(list(p), SamplingParams(max_tokens=n)) for p, n in items]
    for s in seqs:
        engine.add(s)
    while engine.scheduler.has_work():
        engine.step()
    return [s.output_ids for s in seqs]


def solo(model):
    out = []
    for p, n in WORK:
        out += run(make(model, scheduler="none"), [(p, n)])
    return out


@pytest.mark.parametrize("chunk", [1, 3, 16, 64, 1000])
def test_chunking_never_changes_the_output(tiny_model, chunk):
    e = make(tiny_model, chunk)
    assert run(e, WORK) == solo(tiny_model)
    assert e.cache.allocator.num_used == 0


@pytest.mark.parametrize("width", [1, 5, 32])
def test_prompt_split_into_rows_gives_same_output(tiny_model, monkeypatch, width):
    """Packing a prompt into several rows of one forward pass must not change anything."""
    expected = solo(tiny_model)
    monkeypatch.setattr(engine_mod, "PREFILL_ROW_WIDTH", width)
    assert run(make(tiny_model, 0), WORK) == expected
    assert run(make(tiny_model, 20), WORK) == expected


def test_long_prompt_does_not_freeze_running_sequences(tiny_model):
    e = make(tiny_model, chunk_size=16)
    short = Sequence([1, 2], SamplingParams(max_tokens=30))
    e.add(short)
    e.step()  # short prefills and gets its first token
    e.add(Sequence(LONG, SamplingParams(max_tokens=2)))
    steps_with_long_prefilling = 0
    while e.scheduler.running[-1].num_cached < len(LONG) - 1:
        before = len(short.output_ids)
        plan_tokens = e.stats.prefill_tokens
        e.step()
        assert e.stats.prefill_tokens - plan_tokens <= 16  # never more than one chunk per step
        assert len(short.output_ids) == before + 1  # short still got a token this step
        steps_with_long_prefilling += 1
    assert steps_with_long_prefilling >= len(LONG) // 16 - 1


def test_without_chunking_long_prompt_runs_in_one_step(tiny_model):
    e = make(tiny_model, 0)
    e.add(Sequence(LONG, SamplingParams(max_tokens=2)))
    e.step()
    assert e.stats.prefill_tokens == len(LONG) and e.stats.prefill_chunks == 1


def test_chunk_budget_is_shared_between_prompts(tiny_model):
    e = make(tiny_model, chunk_size=10)
    for p in ([1] * 7, [2] * 7, [3] * 7):
        e.add(Sequence(p, SamplingParams(max_tokens=3)))
    plan = e.scheduler.schedule()
    assert [n for _, n in plan.prefill] == [7, 3]  # third prompt waits for the next step


def test_preemption_with_chunking_keeps_outputs_correct(tiny_model):
    expected = solo(tiny_model)
    e = make(tiny_model, chunk_size=8, num_blocks=43)
    assert run(e, WORK) == expected
    assert e.scheduler.num_preemptions > 0
    assert e.cache.allocator.num_used == 0


def test_static_rejects_chunking(tiny_model):
    with pytest.raises(ValueError):
        make(tiny_model, 16, scheduler="static")
