"""Scheduling policies, preemption and memory bookkeeping, on a tiny random model (CPU)."""

import asyncio
import time

import pytest
import torch

from minivllm.engine import AsyncLLMEngine, LLMEngine
from minivllm.kv_cache import BlockAllocator, OutOfBlocks, PagedKVCache
from minivllm.sampling import sample
from minivllm.scheduler import SCHEDULERS
from minivllm.sequence import SamplingParams, Sequence

PROMPTS = [[1, 5, 9, 13], [1, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [1, 40, 41], [1, 99]]
LENGTHS = [12, 3, 20, 7, 15]


def make_engine(model, scheduler="continuous", max_batch_size=8, num_blocks=128, block_size=4):
    cache = PagedKVCache.for_model(model.cfg, num_blocks, block_size, "cpu", torch.float32)
    sched = SCHEDULERS[scheduler](cache, max_batch_size)
    return LLMEngine(model, cache, sched, eos_token_id=None)


def seqs():
    return [Sequence(list(p), SamplingParams(max_tokens=n)) for p, n in zip(PROMPTS, LENGTHS)]


def run_to_end(engine, pending=(), arrive_at=()):
    """Step until idle. pending[i] is added right before step arrive_at[i]."""
    pending, arrive_at = list(pending), list(arrive_at)
    step = 0
    while engine.scheduler.has_work() or pending:
        while pending and arrive_at[0] <= step:
            engine.add(pending.pop(0))
            arrive_at.pop(0)
        engine.step()
        step += 1
    return step


def solo_outputs(model):
    out = []
    for s in seqs():
        e = make_engine(model, "none")
        e.add(s)
        run_to_end(e)
        out.append(s.output_ids)
    return out


@pytest.mark.parametrize("policy", ["continuous", "static", "none"])
def test_batching_never_changes_the_output(tiny_model, policy):
    expected = solo_outputs(tiny_model)
    e = make_engine(tiny_model, policy, max_batch_size=3)
    batch = seqs()
    for s in batch:
        e.add(s)
    run_to_end(e)
    assert [s.output_ids for s in batch] == expected
    assert [len(s.output_ids) for s in batch] == LENGTHS
    assert e.cache.allocator.num_used == 0  # every block was returned


def test_continuous_lets_a_new_request_join_a_running_batch(tiny_model):
    e = make_engine(tiny_model, "continuous")
    long, late = Sequence([1, 2], SamplingParams(max_tokens=30)), Sequence([1, 3], SamplingParams(max_tokens=2))
    steps = run_to_end(e, pending=[long, late], arrive_at=[0, 5])
    assert len(late.output_ids) == 2
    assert e.stats.decode_batch_sizes[2] > 0  # they decoded side by side
    assert steps == 30  # late fit inside long's run instead of adding steps after it


def test_static_makes_a_new_request_wait_for_the_whole_batch(tiny_model):
    e = make_engine(tiny_model, "static")
    e.scheduler.max_wait_s = 0  # start the first group right away
    long, late = Sequence([1, 2], SamplingParams(max_tokens=30)), Sequence([1, 3], SamplingParams(max_tokens=2))
    steps = run_to_end(e, pending=[long, late], arrive_at=[0, 5])
    assert e.stats.decode_batch_sizes.get(2, 0) == 0
    assert late.first_token_time > long.first_token_time
    assert steps >= 30 + 2  # late only started after long finished


def test_static_waits_briefly_for_the_batch_to_fill(tiny_model):
    e = make_engine(tiny_model, "static")
    first = Sequence([1, 2], SamplingParams(max_tokens=5))
    e.add(first)
    assert not e.scheduler.schedule()  # inside the wait window: nothing starts yet
    e.add(Sequence([1, 3], SamplingParams(max_tokens=5)))
    time.sleep(e.scheduler.max_wait_s)
    assert len(e.scheduler.schedule().prefill) == 2  # both start together


def test_no_batching_runs_one_sequence_at_a_time(tiny_model):
    e = make_engine(tiny_model, "none")
    for s in seqs():
        e.add(s)
    run_to_end(e)
    assert set(e.stats.decode_batch_sizes) == {1}


def test_preemption_when_cache_is_full_keeps_outputs_correct(tiny_model):
    expected = solo_outputs(tiny_model)
    # 12 usable blocks of 4 tokens: not enough for all five sequences at once.
    e = make_engine(tiny_model, "continuous", num_blocks=13)
    batch = seqs()
    for s in batch:
        e.add(s)
    run_to_end(e)
    assert e.scheduler.num_preemptions > 0
    assert [s.output_ids for s in batch] == expected
    assert e.cache.allocator.num_used == 0


def test_abort_frees_memory(tiny_model):
    e = make_engine(tiny_model)
    s = Sequence([1, 2, 3], SamplingParams(max_tokens=50))
    e.add(s)
    for _ in range(5):
        e.step()
    assert e.cache.allocator.num_used > 0
    s.aborted = True
    e.step()
    assert s.finish_reason == "abort" and e.cache.allocator.num_used == 0


def test_stops_at_eos(tiny_model):
    e = make_engine(tiny_model)
    probe = Sequence([1, 5, 9], SamplingParams(max_tokens=3))
    e.add(probe)
    run_to_end(e)
    eos = probe.output_ids[1]  # pretend the 2nd generated token is EOS
    e.eos_token_id = eos
    s = Sequence([1, 5, 9], SamplingParams(max_tokens=10))
    e.add(s)
    run_to_end(e)
    assert s.output_ids == probe.output_ids[:2] and s.finish_reason == "stop"


def test_rejects_prompt_longer_than_model(tiny_model):
    e = make_engine(tiny_model)
    with pytest.raises(ValueError):
        e.add(Sequence([1] * 300))


def test_allocator():
    a = BlockAllocator(4)
    got = [a.allocate() for _ in range(3)]
    assert sorted(got) == [1, 2, 3]  # block 0 is reserved for padding
    with pytest.raises(OutOfBlocks):
        a.allocate()
    a.free(got)
    assert a.num_free == 3


def test_sampling_greedy_and_top_p():
    logits = torch.tensor([[0.0, 5.0, 1.0], [3.0, 0.0, 0.0]])
    assert sample(logits, [0.0, 0.0], [1.0, 1.0]) == [1, 0]
    # A tiny top_p keeps only the most likely token, even with sampling on.
    assert sample(logits, [1.0, 1.0], [0.01, 0.01]) == [1, 0]


async def test_async_engine_streams_every_token(tiny_model):
    engine = AsyncLLMEngine(make_engine(tiny_model))
    engine.start()
    try:

        async def one(prompt, n):
            return [ev.token async for ev in engine.generate(prompt, SamplingParams(max_tokens=n))]

        results = await asyncio.gather(*(one(p, n) for p, n in zip(PROMPTS, LENGTHS)))
        assert [len(r) for r in results] == LENGTHS
        assert results == solo_outputs(tiny_model)
    finally:
        engine.shutdown()
