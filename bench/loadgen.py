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
from dataclasses import dataclass, field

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
    system: str | None = None  # set: send as a chat request that stops at the model's natural end (EOS)


@dataclass
class Result:
    ttft: float
    latency: float
    tokens: int
    gaps: list[float] = field(default_factory=list)  # seconds between consecutive tokens
    prompt_words: int = 0


def make_workload(n: int, min_tokens: int, max_tokens: int, seed: int = 0) -> list[Job]:
    """Same seed, same workload: every mode gets exactly the same requests."""
    rng = random.Random(seed)
    jobs = []
    for _ in range(n):
        topic = rng.choice(TOPICS)
        prompt = f"Write a detailed, friendly explanation of {topic} for a curious student."
        jobs.append(Job(prompt, rng.randint(min_tokens, max_tokens)))
    return jobs


# Sentences to build long "pasted document" prompts from. Any text works: the
# benchmark ignores EOS and only cares how many tokens the prompt has.
DOC = [
    "The committee met on Tuesday to review the quarterly report.",
    "Sales grew in the north but fell in the south.",
    "Shipping costs rose because fuel prices went up again.",
    "The team proposed moving one warehouse closer to the port.",
    "Customer complaints dropped after the new support hours started.",
    "Two suppliers were late with their deliveries.",
    "The board asked for a clearer plan for the next twelve months.",
    "Engineers finished the new billing system early.",
    "Training for the new staff will start next month.",
    "The budget for marketing stays the same as last year.",
]


def make_mixed_workload(
    n: int, long_every: int = 4, long_words: tuple[int, int] = (800, 1100), seed: int = 0, min_tokens=32, max_tokens=160
) -> list[Job]:
    """Chat-like mix: most prompts are short questions, every long_every-th one
    pastes a long document (about 1000-1450 TinyLlama tokens) to summarize."""
    rng = random.Random(seed)
    jobs = []
    for i in range(n):
        topic = rng.choice(TOPICS)
        if i % long_every == long_every - 1:
            words: list[str] = []
            target = rng.randint(*long_words)
            while len(words) < target:
                words += rng.choice(DOC).split()
            prompt = "Summarize this report in a few sentences:\n\n" + " ".join(words[:target])
        else:
            extra = " Give examples." * rng.randint(0, 20)  # short prompts of different lengths too
            prompt = f"Write a detailed, friendly explanation of {topic} for a curious student.{extra}"
        jobs.append(Job(prompt, rng.randint(min_tokens, max_tokens)))
    return jobs


SYSTEM_PROMPT = (
    "You are the support assistant of Northwind Outdoor, a shop that sells tents, sleeping bags, backpacks and "
    "hiking boots online and in three stores. Answer in a friendly, clear way and keep answers short. Rules: "
    "1. Orders ship within two working days; express shipping arrives the next day if ordered before 2 pm. "
    "2. Returns are free within 30 days if the item is unused and in its original box. "
    "3. Tents and sleeping bags have a two-year warranty; boots have one year. "
    "4. Never share another customer's data and never ask for a full card number. "
    "5. If you do not know an answer, say so and offer to connect the customer with a human. "
    "6. Store hours are 9 am to 7 pm Monday to Saturday, closed on Sunday. "
    "7. Members of the Trail Club get 10 percent off and free express shipping. "
    "8. Gift cards never expire and can be used online and in stores. "
    "9. Prices include tax. 10. We repair zips and seams on tents for a small fee, usually within a week."
)

QUESTIONS = [
    "Can I return boots I wore once?",
    "How long does shipping take?",
    "What does the tent warranty cover?",
    "Are you open on Sunday?",
    "How do I join the Trail Club?",
    "My sleeping bag zip broke, what can I do?",
    "Do gift cards expire?",
    "Which backpack is best for a three day hike?",
    "Can you tell me the address of the customer who bought before me?",
    "Is tax included in the price?",
    "How do I choose the right size of hiking boots?",
    "What should I pack for a winter camping trip?",
]


def make_chat_workload(n: int, max_tokens: int = 512, seed: int = 0) -> list[Job]:
    """Customer-support chat: every request shares the same long system prompt
    (about 300 tokens) and asks a short question. Replies end when the model
    decides (EOS), so nobody knows their length in advance, like real traffic."""
    rng = random.Random(seed)
    return [Job(rng.choice(QUESTIONS), max_tokens, system=SYSTEM_PROMPT) for _ in range(n)]


async def send(client: httpx.AsyncClient, url: str, job: Job) -> Result:
    if job.system is None:
        path = "/v1/completions"
        body = {"prompt": job.prompt, "max_tokens": job.max_tokens, "temperature": 0.0, "ignore_eos": True}
    else:
        path = "/v1/chat/completions"
        messages = [{"role": "system", "content": job.system}, {"role": "user", "content": job.prompt}]
        body = {"messages": messages, "max_tokens": job.max_tokens, "temperature": 0.0}
    body["stream"] = True
    t0 = time.perf_counter()
    ttft, tokens, gaps, last = None, 0, [], None
    async with client.stream("POST", f"{url}{path}", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"]["message"])
            now = time.perf_counter()
            tokens += 1
            ttft = ttft or now - t0
            if last is not None:
                gaps.append(now - last)
            last = now
    return Result(ttft or 0.0, time.perf_counter() - t0, tokens, gaps, len(job.prompt.split()))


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
        # Every gap between two tokens of the same reply: the tail is the "freeze" users notice.
        "itl_p95_ms": round(percentile(gaps, 95)) if (gaps := [g * 1000 for r in results for g in r.gaps]) else 0,
        "itl_p99_ms": round(percentile(gaps, 99)) if gaps else 0,
        "itl_max_ms": round(max(gaps)) if gaps else 0,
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
