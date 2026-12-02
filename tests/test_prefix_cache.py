"""Prefix caching (shared blocks) and the KV memory policies used as baselines."""

import pytest
import torch

from minivllm.engine import LLMEngine
from minivllm.kv_cache import BlockAllocator, PagedKVCache
from minivllm.scheduler import SCHEDULERS
from minivllm.sequence import SamplingParams, Sequence

SYSTEM = [1] + [(11 * i) % 120 + 3 for i in range(37)]  # 38-token "system prompt", block size 4
QUESTIONS = [[50, 51], [60, 61, 62, 63, 64], [70], [80, 81, 82]]
LENGTHS = [9, 5, 12, 7]


def make(model, prefix=False, chunk=0, policy="paged", num_blocks=256, block_size=4, max_batch_size=8):
    cache = PagedKVCache.for_model(model.cfg, num_blocks, block_size, "cpu", torch.float32, prefix_caching=prefix)
    kw = {"chunk_size": chunk} if chunk else {}
    sched = SCHEDULERS["continuous"](cache, max_batch_size, kv_policy=policy, **kw)
    e = LLMEngine(model, cache, sched, eos_token_id=None)
    return e


def requests():
    return [Sequence(SYSTEM + q, SamplingParams(max_tokens=n)) for q, n in zip(QUESTIONS, LENGTHS)]


def run(engine, seqs, one_by_one=False):
    for s in seqs:
        engine.add(s)
        if one_by_one:  # each request arrives after the previous one finished
            while engine.scheduler.has_work():
                engine.step()
    while engine.scheduler.has_work():
        engine.step()
    return [s.output_ids for s in seqs]


@pytest.fixture
def expected(tiny_model):
    return run(make(tiny_model), requests())


@pytest.mark.parametrize("one_by_one", [False, True])
@pytest.mark.parametrize("chunk", [0, 8])
def test_prefix_caching_never_changes_the_output(tiny_model, expected, one_by_one, chunk):
    e = make(tiny_model, prefix=True, chunk=chunk)
    assert run(e, requests(), one_by_one) == expected
    assert e.cache.allocator.num_used == 0
    if one_by_one:  # later requests reuse the 9 full blocks of the system prompt
        assert e.scheduler.prefix_hit_tokens == 3 * 9 * 4


def test_running_sequences_share_physical_blocks(tiny_model):
    e = make(tiny_model, prefix=True)
    first, second = requests()[:2]
    e.add(first)
    e.step()  # first's prompt is now cached
    e.add(second)
    e.step()
    shared = first.block_table[:9]
    assert second.block_table[:9] == shared
    assert all(e.cache.allocator.refs[b] == 2 for b in shared)
    assert set(first.block_table[9:]).isdisjoint(second.block_table[9:])


def test_finished_prompts_stay_cached_until_memory_is_needed(tiny_model):
    e = make(tiny_model, prefix=True, num_blocks=40)
    run(e, requests()[:1])
    alloc = e.cache.allocator
    assert alloc.num_used == 0 and alloc.num_cached > 0  # counted as free, still findable
    # Unrelated prompts fill the cache: the old blocks get recycled, outputs stay right.
    others = [
        Sequence([2] + [(5 * i + k) % 120 + 3 for i in range(60)], SamplingParams(max_tokens=10)) for k in range(4)
    ]
    solo = [run(make(tiny_model), [Sequence(list(s.prompt_ids), SamplingParams(max_tokens=10))])[0] for s in others]
    assert run(e, others) == solo
    assert alloc.num_used == 0


def test_identical_prompt_still_computes_last_token(tiny_model):
    e = make(tiny_model, prefix=True)
    prompt = SYSTEM[:32]  # exactly 8 blocks
    a, b = Sequence(list(prompt), SamplingParams(max_tokens=4)), Sequence(list(prompt), SamplingParams(max_tokens=4))
    run(e, [a, b], one_by_one=True)
    assert a.output_ids == b.output_ids
    assert e.scheduler.prefix_hit_tokens == 7 * 4  # the last block is recomputed, not shared


@pytest.mark.parametrize("chunk", [0, 8])
def test_prefix_caching_with_preemption(tiny_model, expected, chunk):
    e = make(tiny_model, prefix=True, chunk=chunk, num_blocks=16)
    assert run(e, requests()) == expected
    assert e.scheduler.num_preemptions > 0
    assert e.cache.allocator.num_used == 0


@pytest.mark.parametrize("policy", ["reserve", "max_len"])
def test_reservation_policies_same_output_fewer_sequences(tiny_model, expected, policy):
    e = make(tiny_model, policy=policy, num_blocks=150)
    e.scheduler.max_model_len = 256
    assert run(e, requests()) == expected
    assert e.scheduler.num_preemptions == 0  # memory is reserved up front, never runs out mid-way
    if policy == "max_len":  # 64 blocks per request: only 2 of the 4 fit at once
        assert e.stats.running_peak == 2
    assert e.cache.allocator.num_used == 0


def test_paged_uses_memory_better_than_reserving(tiny_model):
    util = {}
    for policy in ("paged", "reserve", "max_len"):
        e = make(tiny_model, policy=policy)
        e.scheduler.max_model_len = 64
        run(e, requests())
        util[policy] = e.snapshot()["kv_utilization"]
    assert util["paged"] > util["reserve"] > util["max_len"]
    assert util["paged"] > 0.8


def test_allocator_refcounts_and_lru_recycling():
    a = BlockAllocator(4)
    x, y, z = a.allocate(), a.allocate(), a.allocate()
    a.register(x, 111)
    a.register(y, 222)
    a.share(x)
    a.free([x, y, z])
    assert a.refs[x] == 1 and a.num_used == 1  # x is still used once
    a.free([x])
    assert a.num_used == 0 and a.num_cached == 2  # x, y keep their contents
    a.share(x)  # a new request reuses x
    assert a.num_used == 1 and a.num_cached == 1
    assert a.allocate() == z  # truly free blocks go first
    assert a.allocate() == y and 222 not in a.block_of  # then the cached one is recycled
