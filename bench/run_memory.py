"""KV cache memory benchmark: how many conversations fit, and how well the memory is used.

Same KV memory budget, same 32 users, same customer-support chat workload (a
shared ~300-token system prompt, replies end at EOS, max_tokens 512). One
server per policy, started one after another:

- max_len:  reserve the model's full 2048-token context per request (naive)
- reserve:  reserve prompt + max_tokens per request
- paged:    16-token blocks on demand (vLLM's PagedAttention idea)
- prefix:   paged + prefix caching (the shared system prompt is stored once)

    python -m bench.run_memory
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import time

import httpx

from bench.loadgen import make_chat_workload, run_level, summarize
from bench.run_bench import RESULTS, start_server, wait_healthy

CONFIGS = {
    "max_len": {"KV_POLICY": "max_len"},
    "reserve": {"KV_POLICY": "reserve"},
    "paged": {"KV_POLICY": "paged"},
    "prefix": {"KV_POLICY": "paged", "PREFIX_CACHING": "1"},
}


async def one_config(name: str, args) -> dict:
    port = 8301
    proc = start_server("continuous", port, args.max_batch, args.kv_gb, CONFIGS[name], f"server_mem_{name}.log")
    url = f"http://127.0.0.1:{port}"
    try:
        wait_healthy(url)
        await run_level(url, 2, make_chat_workload(2, max_tokens=4, seed=99))  # warm-up
        async with httpx.AsyncClient() as client:
            await client.post(f"{url}/stats/reset")
            results, wall = await run_level(url, args.concurrency, make_chat_workload(args.requests, args.max_tokens))
            stats = (await client.get(f"{url}/stats")).json()
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    keys = ["kv_blocks_total", "mean_running", "peak_running", "mean_kv_blocks_used", "peak_kv_blocks_used",
            "kv_utilization", "prefix_hit_rate", "prompt_tokens", "prefix_hit_tokens", "preemptions",
            "mean_decode_batch"]  # fmt: skip
    row = {"policy": name, "concurrency": args.concurrency, "kv_gb": args.kv_gb, **summarize(results, wall)}
    row |= {k: stats[k] for k in keys}
    print(json.dumps(row), flush=True)
    return row


async def bench(args) -> list[dict]:
    rows = []
    for name in args.policies:
        rows.append(await one_config(name, args))
        await asyncio.sleep(args.cooldown)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--requests", type=int, default=96)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--kv-gb", type=float, default=0.25, help="small on purpose, so memory is the limit")
    ap.add_argument("--cooldown", type=float, default=10.0)
    ap.add_argument("--out", default="memory_mps")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = asyncio.run(bench(args))
    with open(RESULTS / f"{args.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"machine": platform.machine(), "system": platform.platform(), "args": vars(args),
            "minutes": round((time.time() - t0) / 60, 1)}  # fmt: skip
    (RESULTS / f"{args.out}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {RESULTS / (args.out + '.csv')} in {meta['minutes']} min")


if __name__ == "__main__":
    main()
