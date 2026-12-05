"""The engine: runs scheduler steps on the model and hands tokens to callers.

LLMEngine.step() is synchronous and does one iteration:
    scheduler.schedule() -> prefill new sequences (or one chunk of their prompt)
    -> decode running ones -> sample -> finish

AsyncLLMEngine runs that loop on a background thread and gives each request
an async iterator of tokens, so a web server can stream them while the GPU
keeps working on everyone else.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from minivllm.kv_cache import PagedKVCache
from minivllm.model import LlamaModel, load_model
from minivllm.sampling import sample
from minivllm.scheduler import SCHEDULERS, Scheduler
from minivllm.sequence import SamplingParams, Sequence


@dataclass
class EngineConfig:
    model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    scheduler: str = "continuous"  # continuous | static | none
    max_batch_size: int = 32
    block_size: int = 16
    kv_cache_gb: float = 1.0
    max_prefill_tokens: int = 4096
    chunk_size: int = 0  # chunked prefill: max prompt tokens per step, 0 = off
    prefix_caching: bool = False  # reuse cached blocks of identical prompt prefixes
    kv_policy: str = "paged"  # paged | reserve | max_len (baselines, see scheduler.py)
    device: str = "auto"
    dtype: str = "float16"
    max_model_len: int = 0  # longest prompt + reply in tokens, 0 = the model's own limit

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"


@dataclass
class TokenEvent:
    seq: Sequence
    token: int
    finished: bool


@dataclass
class Stats:
    steps: int = 0
    prefill_tokens: int = 0
    generated_tokens: int = 0
    prefill_chunks: int = 0
    # KV memory, sampled once per step while anything is running
    mem_samples: int = 0
    running_sum: int = 0
    running_peak: int = 0
    blocks_used_sum: int = 0
    blocks_used_peak: int = 0
    tokens_held_sum: int = 0  # tokens the running sequences hold (shared ones counted per sequence)
    decode_batch_sizes: Counter = field(default_factory=Counter)
    busy_seconds: float = 0.0


# Prompt tokens are packed into rows of at most this many tokens. A batch is a
# padded [rows, width] tensor, so one 1500-token prompt next to three 20-token
# ones would otherwise pad everything to 1500. A row may continue the row above
# it: each layer writes every row's K/V to the cache before any row reads, so
# later rows see the earlier ones' tokens.
PREFILL_ROW_WIDTH = 128


class LLMEngine:
    def __init__(self, model: LlamaModel, cache: PagedKVCache, scheduler: Scheduler,
                 eos_token_id: int | Iterable[int] | None, max_model_len: int = 0):
        self.model = model
        self.cache = cache
        self.scheduler = scheduler
        self.eos_token_id = eos_token_id
        limit = model.cfg.max_position_embeddings
        self.max_model_len = min(max_model_len, limit) if max_model_len > 0 else limit
        scheduler.max_model_len = self.max_model_len
        self.stats = Stats()

    @property
    def eos_token_id(self) -> frozenset[int]:
        """Every token id that ends a reply (chat models often have more than one)."""
        return self._stop_ids

    @eos_token_id.setter
    def eos_token_id(self, value: int | Iterable[int] | None) -> None:
        if value is None:
            self._stop_ids = frozenset()
        elif isinstance(value, int):
            self._stop_ids = frozenset([value])
        else:
            self._stop_ids = frozenset(value)

    @classmethod
    def build(cls, model: LlamaModel, cfg: EngineConfig, device: str,
              eos_token_id: int | Iterable[int] | None) -> LLMEngine:
        dtype = getattr(torch, cfg.dtype)
        per_block = PagedKVCache.bytes_per_token(model.cfg, dtype) * cfg.block_size
        num_blocks = max(2, int(cfg.kv_cache_gb * 1024**3 // per_block))
        cache = PagedKVCache.for_model(model.cfg, num_blocks, cfg.block_size, device, dtype, cfg.prefix_caching)
        kw = {"chunk_size": cfg.chunk_size} if cfg.chunk_size else {}
        scheduler = SCHEDULERS[cfg.scheduler](
            cache, cfg.max_batch_size, cfg.max_prefill_tokens, kv_policy=cfg.kv_policy, **kw
        )
        return cls(model, cache, scheduler, eos_token_id, cfg.max_model_len)

    def add(self, seq: Sequence) -> None:
        if not seq.prompt_ids:
            raise ValueError("empty prompt")
        room = self.max_model_len - len(seq.prompt_ids)
        if room < 1:
            raise ValueError(f"prompt is longer than the model's {self.max_model_len} token limit")
        seq.params.max_tokens = max(1, min(seq.params.max_tokens, room))
        longest = max(len(seq.prompt_ids) + seq.params.max_tokens, self.scheduler.reserve_tokens(seq))
        if self.cache.blocks_needed(longest) > self.cache.allocator.num_blocks - 1:
            raise ValueError("request does not fit in the KV cache")
        self.scheduler.add(seq)

    def step(self) -> list[TokenEvent]:
        sched = self.scheduler
        for seq in [s for s in (*sched.running, *sched.waiting) if s.aborted]:
            sched.finish(seq, "abort")

        plan = sched.schedule()
        if not plan:
            return []
        t0 = time.perf_counter()
        events: list[TokenEvent] = []
        if plan.prefill:
            events += self._run(plan.prefill, is_prefill=True)
        if plan.decode:
            events += self._run([(s, 1) for s in plan.decode], is_prefill=False)
        self.stats.steps += 1
        self.stats.busy_seconds += time.perf_counter() - t0
        self._sample_memory()
        if plan.decode:
            self.stats.decode_batch_sizes[len(plan.decode)] += 1
        return events

    def _run(self, work: list[tuple[Sequence, int]], is_prefill: bool) -> list[TokenEvent]:
        """Process n uncached tokens of each sequence; sample for those that reach their end."""
        rows, starts, tables, last_row = [], [], [], []
        width = min(PREFILL_ROW_WIDTH, max(n for _, n in work))
        for seq, n in work:
            toks = seq.all_ids[seq.num_cached : seq.num_cached + n]
            for i in range(0, n, width):
                rows.append(toks[i : i + width])
                starts.append(seq.num_cached + i)
                tables.append(seq.block_table)
            last_row.append(len(rows) - 1)
        layout = self.cache.build_layout(rows, starts, tables)
        logits = self.model(self.cache, layout)

        # A sequence whose chunk stops before the end of its prompt has nothing to sample yet.
        done = [(seq, n, r) for (seq, n), r in zip(work, last_row) if seq.num_cached + n == len(seq)]
        for seq, n in work:
            if is_prefill:
                self.stats.prefill_tokens += n
                self.stats.prefill_chunks += 1
            seq.num_cached += n
            if self.cache.prefix_caching and seq.num_cached // self.cache.block_size > len(seq.block_hashes):
                self.cache.register_full_blocks(seq.block_table, seq.block_hashes, seq.all_ids, seq.num_cached)
        if not done:
            return []
        logits = logits[torch.tensor([r for _, _, r in done], device=logits.device)]
        next_ids = sample(logits, [s.params.temperature for s, _, _ in done], [s.params.top_p for s, _, _ in done])
        now = time.perf_counter()

        events = []
        for (seq, _, _), tok in zip(done, next_ids):
            seq.output_ids.append(tok)
            seq.first_token_time = seq.first_token_time or now
            self.stats.generated_tokens += 1
            reason = self._finish_reason(seq, tok)
            if reason:
                self.scheduler.finish(seq, reason)
            events.append(TokenEvent(seq, tok, reason is not None))
        return events

    def _sample_memory(self) -> None:
        running = self.scheduler.running
        if not running:
            return
        s, used = self.stats, self.cache.allocator.num_used
        s.mem_samples += 1
        s.running_sum += len(running)
        s.running_peak = max(s.running_peak, len(running))
        s.blocks_used_sum += used
        s.blocks_used_peak = max(s.blocks_used_peak, used)
        s.tokens_held_sum += sum(seq.num_cached for seq in running)

    def _finish_reason(self, seq: Sequence, tok: int) -> str | None:
        if tok in self._stop_ids and not seq.params.ignore_eos:
            return "stop"
        if len(seq.output_ids) >= seq.params.max_tokens or len(seq) >= self.max_model_len:
            return "length"
        return None

    def snapshot(self) -> dict:
        s, sched, alloc = self.stats, self.scheduler, self.cache.allocator
        total = sum(s.decode_batch_sizes.values())
        mean_batch = sum(b * n for b, n in s.decode_batch_sizes.items()) / total if total else 0.0
        return {
            "scheduler": sched.name,
            "chunk_size": sched.chunk_size,
            "max_batch_size": sched.max_batch_size,
            "running": len(sched.running),
            "waiting": len(sched.waiting),
            "steps": s.steps,
            "prefill_tokens": s.prefill_tokens,
            "prefill_chunks": s.prefill_chunks,
            "generated_tokens": s.generated_tokens,
            "mean_decode_batch": round(mean_batch, 2),
            "decode_batch_sizes": dict(sorted(s.decode_batch_sizes.items())),
            "preemptions": sched.num_preemptions,
            "kv_blocks_used": alloc.num_used,
            "kv_blocks_total": alloc.num_blocks - 1,
            "kv_policy": sched.kv_policy,
            "prefix_caching": self.cache.prefix_caching,
            "prompt_tokens": sched.prompt_tokens,
            "prefix_hit_tokens": sched.prefix_hit_tokens,
            "prefix_hit_rate": round(sched.prefix_hit_tokens / sched.prompt_tokens, 3) if sched.prompt_tokens else 0.0,
            "mean_running": round(s.running_sum / m, 2) if (m := s.mem_samples) else 0.0,
            "peak_running": s.running_peak,
            "mean_kv_blocks_used": round(s.blocks_used_sum / m, 1) if m else 0.0,
            "peak_kv_blocks_used": s.blocks_used_peak,
            # Tokens held per reserved token slot. Below 1: reserved but empty
            # memory. Above 1: shared prefix blocks serve several sequences.
            "kv_utilization": round(s.tokens_held_sum / (s.blocks_used_sum * self.cache.block_size), 3)
            if s.blocks_used_sum
            else 0.0,
            "busy_seconds": round(s.busy_seconds, 2),
        }

    def reset_stats(self) -> None:
        self.stats = Stats()
        self.scheduler.num_preemptions = 0
        self.scheduler.prompt_tokens = self.scheduler.prefix_hit_tokens = 0


class AsyncLLMEngine:
    """Runs LLMEngine on a background thread; callers await tokens per request."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self._inbox: queue.Queue[Sequence] = queue.Queue()
        self._streams: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._wake = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self.error: BaseException | None = None

    def start(self) -> None:
        self._thread.start()

    def shutdown(self) -> None:
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=10)

    async def generate(self, prompt_ids: list[int], params: SamplingParams) -> AsyncIterator[TokenEvent]:
        if self.error:
            raise RuntimeError("engine crashed") from self.error
        seq = Sequence(prompt_ids=list(prompt_ids), params=params)
        out: asyncio.Queue = asyncio.Queue()
        self._streams[seq.id] = (asyncio.get_running_loop(), out)
        self._inbox.put(seq)
        self._wake.set()
        try:
            while True:
                item = await out.get()
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.finished:
                    return
        finally:
            # Client went away (or we finished): make sure the engine stops working on it.
            seq.aborted = True
            self._streams.pop(seq.id, None)
            self._wake.set()

    def _loop(self) -> None:
        engine = self.engine
        try:
            while not self._stop:
                while not self._inbox.empty():
                    seq = self._inbox.get_nowait()
                    try:
                        engine.add(seq)
                    except ValueError as e:
                        self._send(seq, e)
                if not engine.scheduler.has_work():
                    self._wake.wait(timeout=0.5)
                    self._wake.clear()
                    continue
                events = engine.step()
                if not events:  # e.g. static batching waiting for its batch to fill
                    self._wake.wait(timeout=0.002)
                    self._wake.clear()
                for ev in events:
                    self._send(ev.seq, ev)
        except BaseException as e:  # surface crashes to every waiting caller
            self.error = e
            for loop, q in list(self._streams.values()):
                loop.call_soon_threadsafe(q.put_nowait, RuntimeError(f"engine crashed: {e!r}"))
            raise

    def _send(self, seq: Sequence, item) -> None:
        target = self._streams.get(seq.id)
        if target:
            loop, q = target
            loop.call_soon_threadsafe(q.put_nowait, item)


def resolve_model_path(name: str) -> Path:
    """A local folder, or a Hugging Face repo id (downloaded once into HF_HOME)."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "merges.txt"]))


def load_engine(cfg: EngineConfig):
    """Returns (LLMEngine, tokenizer)."""
    from transformers import AutoTokenizer

    path = resolve_model_path(cfg.model)
    device = cfg.resolved_device()
    model = load_model(path, device, getattr(torch, cfg.dtype))
    tokenizer = AutoTokenizer.from_pretrained(path)
    return LLMEngine.build(model, cfg, device, stop_token_ids(path, tokenizer)), tokenizer


def stop_token_ids(path: Path, tokenizer) -> set[int]:
    """The tokenizer's EOS plus any listed in generation_config.json.

    Qwen2.5-Instruct ends a chat turn with <|im_end|> but its generation config
    also stops on <|endoftext|>; checking only one of them lets replies run on.
    """
    ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    gen = path / "generation_config.json"
    if gen.exists():
        eos = json.loads(gen.read_text()).get("eos_token_id")
        ids.update(eos if isinstance(eos, list) else [eos] if eos is not None else [])
    return ids
