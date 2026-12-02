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
prompt, or a chunk of it) and sequences to decode (generate one more token).

Chunked prefill (continuous and no-batching only, off unless chunk_size is
set): a step does at most chunk_size prompt tokens of prefill work. A long
prompt is split across several steps, and the running sequences keep
decoding in every one of them instead of freezing until the whole prompt is
processed (the idea from Sarathi-Serve and vLLM's chunked prefill).

KV memory policy (kv_policy), to measure what paging buys:
- "paged": blocks on demand as the sequence grows (the default, vLLM style).
- "reserve": reserve prompt + max_tokens up front, like systems that know
  the request's limit but not when it will stop (Orca-style).
- "max_len": reserve the model's full context (2048 tokens) per request,
  like a static per-slot cache. The naive baseline.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from minivllm.kv_cache import PagedKVCache
from minivllm.sequence import Sequence, Status


@dataclass
class Step:
    # (sequence, how many of its uncached tokens to process this step)
    prefill: list[tuple[Sequence, int]] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.prefill or self.decode)


KV_POLICIES = ("paged", "reserve", "max_len")


class Scheduler:
    name = "base"

    def __init__(
        self,
        cache: PagedKVCache,
        max_batch_size: int = 32,
        max_prefill_tokens: int = 4096,
        chunk_size: int = 0,
        kv_policy: str = "paged",
    ):
        if kv_policy not in KV_POLICIES:
            raise ValueError(f"kv_policy must be one of {KV_POLICIES}")
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.max_prefill_tokens = max_prefill_tokens
        self.chunk_size = chunk_size  # 0 = whole prompts in one step
        self.kv_policy = kv_policy
        self.max_model_len = 2048  # set by the engine from the model config
        self.prompt_tokens = 0  # prompt tokens admitted (recomputed ones after preemption count again)
        self.prefix_hit_tokens = 0  # of those, how many came from the prefix cache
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

    def reserve_tokens(self, seq: Sequence) -> int:
        """Cache room taken when the sequence is admitted."""
        if self.kv_policy == "max_len":
            return self.max_model_len
        if self.kv_policy == "reserve":
            return len(seq.prompt_ids) + seq.params.max_tokens
        return len(seq) + 1  # paged: the prompt and the next token

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        self._free(seq)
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

    def _free(self, seq: Sequence) -> None:
        self.cache.release(seq.block_table)
        seq.block_hashes.clear()

    def _preempt(self, seq: Sequence) -> None:
        self._free(seq)
        seq.num_cached = 0
        seq.status = Status.WAITING
        self.running.remove(seq)
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def _admit(self, limit: int, keep_free: int, budget: int) -> list[tuple[Sequence, int]]:
        """Move waiting sequences to running while rows, prefill budget and cache room allow.

        Without chunking a prompt runs whole (the first one even if it is over
        budget). With chunking, the last admitted prompt may only get a part
        of the budget and continues in the next steps.
        """
        admitted: list[tuple[Sequence, int]] = []
        bs = self.cache.block_size
        while self.waiting and len(admitted) < limit and budget > 0:
            seq = self.waiting[0]
            hits = self.cache.match_prefix(seq.all_ids)  # [] unless prefix caching is on
            n = len(seq) - len(hits) * bs  # tokens that still need computing
            if self.chunk_size:
                n = min(n, budget)
            elif admitted and n > budget:
                break
            # Blocks for the whole prompt (+1 token, or the policy's reservation)
            # are taken up front, so a half-prefilled sequence never runs out of
            # room mid-prompt. Reused cached blocks cost nothing new, except the
            # ones currently counted as free.
            reserve = max(self.reserve_tokens(seq), len(seq) + 1)
            need = self.cache.blocks_needed(reserve) - len(hits) + self.cache.num_reclaimable(hits)
            if not self.cache.can_fit(need + keep_free):
                break
            self.waiting.popleft()
            self.cache.take_prefix(seq.block_table, seq.block_hashes, hits)
            seq.num_cached = len(hits) * bs
            self.cache.ensure_capacity(seq.block_table, reserve if self.kv_policy != "paged" else len(seq))
            seq.status = Status.RUNNING
            self.running.append(seq)
            admitted.append((seq, n))
            budget -= n
            self.prompt_tokens += len(seq)
            self.prefix_hit_tokens += len(hits) * bs
        return admitted

    def _continue_prefills(self, ready: list[Sequence]) -> tuple[list[tuple[Sequence, int]], list[Sequence], int]:
        """Split running sequences into half-prefilled ones (next chunk) and decoders.

        Returns (prefill chunks, decode sequences, prefill budget left).
        """
        budget = self.chunk_size or self.max_prefill_tokens
        prefill, decode = [], []
        for seq in ready:  # oldest first
            left = len(seq) - seq.num_cached
            if left == 1:
                decode.append(seq)
            elif budget > 0:
                n = min(left, budget)
                prefill.append((seq, n))
                budget -= n
            # else: no budget left this step, the sequence just waits a step
        return prefill, decode, budget


class ContinuousScheduler(Scheduler):
    name = "continuous"

    def schedule(self) -> Step:
        ready = self._reserve_decode_slots()
        prefill, decode, budget = self._continue_prefills(ready)
        # Keep one free block per running sequence so they can keep growing
        # without immediately preempting the newcomers.
        free_rows = self.max_batch_size - len(self.running)
        prefill += self._admit(free_rows, keep_free=len(self.running), budget=budget)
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
        self,
        cache: PagedKVCache,
        max_batch_size: int = 32,
        max_prefill_tokens: int = 4096,
        chunk_size: int = 0,
        kv_policy: str = "paged",
        max_wait_s: float = 0.05,
    ):
        if chunk_size:
            raise ValueError("chunked prefill is only implemented for the continuous and none schedulers")
        super().__init__(cache, max_batch_size, max_prefill_tokens, kv_policy=kv_policy)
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
        return Step(prefill=self._admit(self.max_batch_size, keep_free=0, budget=self.max_prefill_tokens))

    def finish(self, seq: Sequence, reason: str) -> None:
        super().finish(seq, reason)
        if not self.running:
            self._free_since = time.perf_counter()


class NoBatchingScheduler(ContinuousScheduler):
    name = "none"

    def __init__(
        self,
        cache: PagedKVCache,
        max_batch_size: int = 1,
        max_prefill_tokens: int = 4096,
        chunk_size: int = 0,
        kv_policy: str = "paged",
    ):
        super().__init__(cache, 1, max_prefill_tokens, chunk_size, kv_policy)


SCHEDULERS = {s.name: s for s in (ContinuousScheduler, StaticScheduler, NoBatchingScheduler)}
