"""Closed-loop streaming load generator.

C workers share a list of requests. Each worker sends one request, reads the
SSE stream to the end, then takes the next one. For every request we record
time to first token (TTFT), total latency and the number of tokens.

    python -m bench.loadgen --url http://localhost:8000 --concurrency 1 8 32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass

import httpx

TOPICS = [
    "databases",
    "the history of tea",
    "black holes",
    "how vaccines work",
    "chess openings",
    "the Roman empire",
    "neural networks",
    "coral reefs",
    "jazz",
    "volcanoes",
    "bicycles",
    "the stock market",
    "honeybees",
    "cloud computing",
    "the Nile",
    "origami",
]


@dataclass
class Job:
    prompt: str
    max_tokens: int


@dataclass
class Result:
    ttft: float
    latency: float
    tokens: int


def make_workload(n: int, min_tokens: int, max_tokens: int, seed: int = 0) -> list[Job]:
    """Same seed, same workload: every mode gets exactly the same requests."""
    rng = random.Random(seed)
    jobs = []
    for _ in range(n):
        topic = rng.choice(TOPICS)
        prompt = f"Write a detailed, friendly explanation of {topic} for a curious student."
        jobs.append(Job(prompt, rng.randint(min_tokens, max_tokens)))
    return jobs


async def send(client: httpx.AsyncClient, url: str, job: Job) -> Result:
    body = {"prompt": job.prompt, "max_tokens": job.max_tokens, "temperature": 0.0, "ignore_eos": True, "stream": True}
    t0 = time.perf_counter()
    ttft, tokens = None, 0
    async with client.stream("POST", f"{url}/v1/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"]["message"])
            tokens += 1
            ttft = ttft or time.perf_counter() - t0
    return Result(ttft=ttft or 0.0, latency=time.perf_counter() - t0, tokens=tokens)


async def run_level(url: str, concurrency: int, jobs: list[Job]) -> tuple[list[Result], float]:
    """Returns per-request results and the wall-clock time of the whole level."""
    queue = list(reversed(jobs))
    results: list[Result] = []

    async def worker():
        # One client per worker: a shared connection pool was itself a bottleneck in my last project.
        async with httpx.AsyncClient(timeout=None) as client:
            while queue:
                results.append(await send(client, url, queue.pop()))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - t0


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(results: list[Result], wall: float) -> dict:
    ttft = [r.ttft * 1000 for r in results]
    lat = [r.latency for r in results]
    # Time per output token after the first one: how fast text streams once it starts.
    tpot = [(r.latency - r.ttft) / (r.tokens - 1) * 1000 for r in results if r.tokens > 1]
    total = sum(r.tokens for r in results)
    return {
        "requests": len(results),
        "output_tokens": total,
        "wall_s": round(wall, 2),
        "tokens_per_s": round(total / wall, 1),
        "ttft_p50_ms": round(percentile(ttft, 50)),
        "ttft_p95_ms": round(percentile(ttft, 95)),
        "latency_p50_s": round(percentile(lat, 50), 2),
        "latency_p95_s": round(percentile(lat, 95), 2),
        "tpot_mean_ms": round(sum(tpot) / len(tpot), 1) if tpot else 0.0,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--requests", type=int, default=0, help="per level; default max(8, 2 * concurrency)")
    ap.add_argument("--min-tokens", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=192)
    args = ap.parse_args()
    for c in args.concurrency:
        jobs = make_workload(args.requests or max(8, 2 * c), args.min_tokens, args.max_tokens)
        results, wall = await run_level(args.url, c, jobs)
        print(json.dumps({"concurrency": c, **summarize(results, wall)}))


if __name__ == "__main__":
    asyncio.run(main())
