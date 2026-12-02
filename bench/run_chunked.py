"""Chunked prefill benchmark: 32 users, mixed short and long prompts, with vs without chunking.

One server per chunk size (0 = off), started one after another so they never
share the GPU. Every server gets exactly the same seeded requests.

    python -m bench.run_chunked                          # chunk sizes 0 256 (off vs on)
    python -m bench.run_chunked --chunks 0 128 256 512   # sweep
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import time

import httpx

from bench.loadgen import make_mixed_workload, percentile, run_level, summarize
from bench.run_bench import RESULTS, start_server, wait_healthy


async def one_config(chunk: int, args) -> dict:
    port = 8201
    proc = start_server(
        "continuous",
        port,
        args.max_batch,
        args.kv_gb,
        extra_env={"CHUNK_SIZE": str(chunk)},
        log_name=f"server_chunk{chunk}.log",
    )
    url = f"http://127.0.0.1:{port}"
    try:
        wait_healthy(url)
        await run_level(url, 4, make_mixed_workload(8, seed=99, min_tokens=4, max_tokens=4))  # warm-up
        results, wall = [], 0.0
        for r in range(args.rounds):
            async with httpx.AsyncClient() as client:
                await client.post(f"{url}/stats/reset")
            res, w = await run_level(url, args.concurrency, make_mixed_workload(args.requests, seed=r))
            results += res
            wall += w
        async with httpx.AsyncClient() as client:
            stats = (await client.get(f"{url}/stats")).json()
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    short = [x.ttft * 1000 for x in results if x.prompt_words < args.long_words]
    long = [x.ttft * 1000 for x in results if x.prompt_words >= args.long_words]
    row = {
        "chunk_size": chunk,
        "concurrency": args.concurrency,
        **summarize(results, wall),
        "ttft_short_p50_ms": round(percentile(short, 50)),
        "ttft_short_p95_ms": round(percentile(short, 95)),
        "ttft_long_p50_ms": round(percentile(long, 50)),
        "ttft_long_p95_ms": round(percentile(long, 95)),
        "mean_decode_batch": stats["mean_decode_batch"],
        "preemptions": stats["preemptions"],
    }
    print(json.dumps(row), flush=True)
    return row


async def bench(args) -> list[dict]:
    rows = []
    for chunk in args.chunks:
        rows.append(await one_config(chunk, args))
        await asyncio.sleep(args.cooldown)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 256])
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--requests", type=int, default=96, help="per round; every 4th has a long prompt")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--kv-gb", type=float, default=1.5)
    ap.add_argument("--long-words", type=int, default=300, help="prompts with at least this many words count as long")
    ap.add_argument("--cooldown", type=float, default=10.0)
    ap.add_argument("--out", default="chunked_mps")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = asyncio.run(bench(args))
    with open(RESULTS / f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {
        "machine": platform.machine(),
        "system": platform.platform(),
        "args": vars(args),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (RESULTS / f"{args.out}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {RESULTS / (args.out + '.csv')} in {meta['minutes']} min")


if __name__ == "__main__":
    main()
