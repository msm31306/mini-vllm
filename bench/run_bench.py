"""Benchmark no batching vs static vs continuous batching over HTTP.

Starts one server per scheduler, then for each concurrency level runs the same
seeded workload against each server in turn. Modes are interleaved (and their
order rotated) so that a laptop slowly heating up does not favour whichever
mode happens to run first.

    python -m bench.run_bench                    # default: about 6 minutes
    python -m bench.run_bench --levels 1 8 --quick
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bench.loadgen import make_workload, run_level, summarize

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
MODES = ["none", "static", "continuous"]


def start_server(
    mode: str, port: int, max_batch: int, kv_gb: float, extra_env: dict | None = None, log_name: str | None = None
) -> subprocess.Popen:
    env = {
        **os.environ,
        "SCHEDULER": mode,
        "MAX_BATCH_SIZE": str(max_batch),
        "KV_CACHE_GB": str(kv_gb),
        **(extra_env or {}),
    }
    log = open(RESULTS / (log_name or f"server_{mode}.log"), "w")  # noqa: SIM115 (lives as long as the server)
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(port), "--no-access-log"],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def wait_healthy(url: str, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{url} did not start")


async def bench(args) -> list[dict]:
    urls = {m: f"http://127.0.0.1:{8101 + i}" for i, m in enumerate(MODES)}
    procs = [start_server(m, 8101 + i, args.max_batch, args.kv_gb) for i, m in enumerate(MODES)]
    rows: list[dict] = []
    try:
        for m, url in urls.items():
            wait_healthy(url)
            await run_level(url, 2, make_workload(2, 8, 8, seed=99))  # warm-up (MPS compiles kernels lazily)
        for li, c in enumerate(args.levels):
            jobs = make_workload(max(args.min_requests, 2 * c), args.min_tokens, args.max_tokens)
            order = MODES[li % 3 :] + MODES[: li % 3]
            for m in order:
                if m == "none" and c > args.max_serial_concurrency:
                    continue
                async with httpx.AsyncClient() as client:
                    await client.post(f"{urls[m]}/stats/reset")
                    results, wall = await run_level(urls[m], c, jobs)
                    stats = (await client.get(f"{urls[m]}/stats")).json()
                row = {
                    "mode": m,
                    "concurrency": c,
                    **summarize(results, wall),
                    "mean_decode_batch": stats["mean_decode_batch"],
                    "preemptions": stats["preemptions"],
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
                await asyncio.sleep(args.cooldown)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=30)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--min-requests", type=int, default=8)
    ap.add_argument("--min-tokens", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--kv-gb", type=float, default=0.5)
    ap.add_argument("--cooldown", type=float, default=5.0, help="seconds of rest between runs")
    ap.add_argument(
        "--max-serial-concurrency",
        type=int,
        default=16,
        help="no-batching throughput is flat; skip it above this level to save time",
    )
    ap.add_argument("--out", default="mps")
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
