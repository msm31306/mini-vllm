"""Two small in-process experiments that explain the HTTP benchmark.

1. KV cache on vs off: time to generate each token as the sequence grows.
2. Decode step time vs batch size: why batching is nearly free on a GPU.

    python -m bench.microbench
"""

from __future__ import annotations

import csv
import time

import torch

from bench.run_bench import RESULTS
from minivllm.engine import EngineConfig, resolve_model_path
from minivllm.kv_cache import PagedKVCache
from minivllm.model import load_model


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def kv_cache_experiment(model, device, dtype, prompt_len=64, steps=448, every=32):
    """Time per generated token, with and without the cache, at growing lengths."""
    rows = []
    ids = list(range(100, 100 + prompt_len))
    # With cache: prefill once, then feed one token per step.
    cache = PagedKVCache.for_model(model.cfg, 64, 16, device, dtype)
    table: list[int] = []
    cache.ensure_capacity(table, prompt_len)
    model(cache, cache.build_layout([ids], [0], [table]))
    n = prompt_len
    timings_cached = {}
    for _ in range(steps):
        cache.ensure_capacity(table, n + 1)
        sync(device)
        t0 = time.perf_counter()
        model(cache, cache.build_layout([[7]], [n], [table])).argmax(-1).tolist()
        timings_cached[n] = (time.perf_counter() - t0) * 1000
        n += 1
    # Without cache: every token recomputes the whole sequence from scratch.
    for length in range(prompt_len, prompt_len + steps, every):
        seq = ids + [7] * (length - prompt_len)
        fresh = PagedKVCache.for_model(model.cfg, 64, 16, device, dtype)
        t: list[int] = []
        fresh.ensure_capacity(t, length + 1)
        model(fresh, fresh.build_layout([seq + [7]], [0], [t])).argmax(-1).tolist()  # warm shape
        sync(device)
        t0 = time.perf_counter()
        model(fresh, fresh.build_layout([seq + [7]], [0], [t])).argmax(-1).tolist()
        no_cache = (time.perf_counter() - t0) * 1000
        cached = sum(timings_cached[k] for k in range(length, min(length + 8, n))) / 8
        rows.append({"seq_len": length + 1, "with_cache_ms": round(cached, 2), "without_cache_ms": round(no_cache, 2)})
        print(rows[-1], flush=True)
    return rows


def batch_experiment(model, device, dtype, context=256, sizes=(1, 2, 4, 8, 16, 32, 64)):
    rows = []
    for b in sizes:
        cache = PagedKVCache.for_model(model.cfg, b * (context // 16 + 2) + 2, 16, device, dtype)
        tables = []
        for _ in range(b):
            t: list[int] = []
            cache.ensure_capacity(t, context + 1)
            tables.append(t)
        layout = cache.build_layout([[7]] * b, [context] * b, tables)
        for _ in range(3):
            model(cache, layout).argmax(-1).tolist()
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            model(cache, layout).argmax(-1).tolist()
        ms = (time.perf_counter() - t0) / reps * 1000
        rows.append({"batch_size": b, "step_ms": round(ms, 1), "tokens_per_s": round(b / ms * 1000, 1)})
        print(rows[-1], flush=True)
    return rows


def write(name, rows):
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    cfg = EngineConfig()
    device, dtype = cfg.resolved_device(), getattr(torch, cfg.dtype)
    model = load_model(resolve_model_path(cfg.model), device, dtype)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write("kv_cache.csv", kv_cache_experiment(model, device, dtype))
    time.sleep(10)
    write("batch_size.csv", batch_experiment(model, device, dtype))


if __name__ == "__main__":
    main()
