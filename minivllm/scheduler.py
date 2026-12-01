"""Schedulers decide, before every model step, which sequences run.

Three policies, so they can be compared on equal terms:

- NoBatchingScheduler: one request at a time (still uses the KV cache).
- StaticScheduler: take up to N waiting requests, run them together until the
  LAST one finishes, only then take the next group. Short requests sit idle
  while the longest one finishes, and new arrivals wait for the whole group.
- ContinuousScheduler: decide again at every decode step. Finished sequences
  leave immediately and waiting ones join as soon as there is a free row and
  KV cache room. This is "continuous batching" (Orca, vLLM).

Each call to schedule() returns a Step: sequences to prefill (process their
whole prompt) and sequences to decode (generate one more token).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from minivllm.kv_cache import PagedKVCache
from minivllm.sequence import Sequence, Status


@dataclass
class Step:
    prefill: list[Sequence] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.prefill or self.decode)


class Scheduler:
    name = "base"

    def __init__(self, cache: PagedKVCache, max_batch_size: int = 32, max_prefill_tokens: int = 4096):
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.max_prefill_tokens = max_prefill_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    # ---- public ------------------------------------------------------------

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Step:
        raise NotImplementedError

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        self.cache.release(seq.block_table)
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    # ---- shared helpers ----------------------------------------------------

    def _reserve_decode_slots(self) -> list[Sequence]:
        """Make sure every running sequence has cache room for one more token.

        If the pool is full, preempt the newest sequence: free its blocks and put
        it back at the front of the queue. When it runs again its prompt and the
        tokens generated so far are recomputed in one prefill (vLLM's
        "recompute" preemption). Users see a pause, never wrong output.
        """
        ready: list[Sequence] = []
        queue = sorted(self.running, key=lambda s: s.arrival_time)
        while queue:
            seq = queue[0]
            need = self.cache.blocks_needed(len(seq)) - len(seq.block_table)
            if self.cache.can_fit(need):
                self.cache.ensure_capacity(seq.block_table, len(seq))
                ready.append(queue.pop(0))
                continue
            victim = queue.pop()  # newest
            self._preempt(victim)
        return ready

    def _preempt(self, seq: Sequence) -> None:
        self.cache.release(seq.block_table)
        seq.num_cached = 0
        seq.status = Status.WAITING
        self.running.remove(seq)
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def _admit(self, limit: int, keep_free: int) -> list[Sequence]:
        """Move waiting sequences to running while rows, prefill budget and cache room allow."""
        admitted: list[Sequence] = []
        budget = self.max_prefill_tokens
        while self.waiting and len(admitted) < limit:
            seq = self.waiting[0]
            n = len(seq)
            need = self.cache.blocks_needed(n + 1)
            if admitted and n > budget:
                break
            if not self.cache.can_fit(need + keep_free):
                break
            self.waiting.popleft()
            self.cache.ensure_capacity(seq.block_table, n)
            seq.status = Status.RUNNING
            self.running.append(seq)
            admitted.append(seq)
            budget -= n
        return admitted


class ContinuousScheduler(Scheduler):
    name = "continuous"

    def schedule(self) -> Step:
        decode = self._reserve_decode_slots()
        # Keep one free block per running sequence so they can keep growing
        # without immediately preempting the newcomers.
        free_rows = self.max_batch_size - len(self.running)
        prefill = self._admit(free_rows, keep_free=len(self.running))
        return Step(prefill=prefill, decode=decode)


class StaticScheduler(Scheduler):
    """Classic static batching, made as fair as possible.

    Between groups it waits up to max_wait_s for the batch to fill (like the
    dynamic batcher of my previous project), so it does not start a group of
    1 just because the other clients are a few milliseconds late. The timer
    starts when the previous group ends, not when the request arrived.
    """

    name = "static"

    def __init__(
        self, cache: PagedKVCache, max_batch_size: int = 32, max_prefill_tokens: int = 4096, max_wait_s: float = 0.05
    ):
        super().__init__(cache, max_batch_size, max_prefill_tokens)
        self.max_wait_s = max_wait_s
        self._free_since = time.perf_counter()

    def schedule(self) -> Step:
        if self.running:  # the current group is not done: nobody may join
            step = Step(decode=self._reserve_decode_slots())
            if not self.running:
                self._free_since = time.perf_counter()
            return step
        if not self.waiting:
            return Step()
        window_start = max(self._free_since, self.waiting[0].arrival_time)
        if len(self.waiting) < self.max_batch_size and time.perf_counter() - window_start < self.max_wait_s:
            return Step()  # give the batch a moment to fill
        return Step(prefill=self._admit(self.max_batch_size, keep_free=0))

    def finish(self, seq: Sequence, reason: str) -> None:
        super().finish(seq, reason)
        if not self.running:
            self._free_since = time.perf_counter()


class NoBatchingScheduler(ContinuousScheduler):
    name = "none"

    def __init__(self, cache: PagedKVCache, max_batch_size: int = 1, max_prefill_tokens: int = 4096):
        super().__init__(cache, max_batch_size=1, max_prefill_tokens=max_prefill_tokens)


SCHEDULERS = {s.name: s for s in (ContinuousScheduler, StaticScheduler, NoBatchingScheduler)}
