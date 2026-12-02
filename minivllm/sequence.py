"""One generation request and its state as it moves through the scheduler."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum

_ids = itertools.count()


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0 means greedy
    top_p: float = 1.0
    ignore_eos: bool = False  # benchmarks use this to get exact output lengths


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    prompt_ids: list[int]
    params: SamplingParams = field(default_factory=SamplingParams)
    id: int = field(default_factory=lambda: next(_ids))
    output_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    block_hashes: list[int] = field(default_factory=list)  # prefix hash of each full, computed block
    status: Status = Status.WAITING
    finish_reason: str | None = None  # "stop", "length" or "abort"
    num_cached: int = 0  # tokens whose K/V are already in the cache
    arrival_time: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    aborted: bool = False

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    def __len__(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    def tokens_to_compute(self) -> list[int]:
        """Tokens not yet in the KV cache: the prompt (or what is left of it) on prefill, one token on decode."""
        return self.all_ids[self.num_cached :]
