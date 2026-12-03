# Mini vLLM

**Continuous batching served 452 tokens/s to 32 concurrent clients on a fanless MacBook Air (M3 GPU): 13x more than no batching and 1.2x more than static batching, with a p95 time to first token 12x lower than static (0.6 s vs 7.5 s).**

An LLM inference server built from scratch in PyTorch: a Llama model, a paged KV cache, three batching schedulers and an OpenAI-style streaming API with a chat demo. Only the weights (TinyLlama 1.1B) and the tokenizer come from Hugging Face.

![Chat demo: a streamed reply, then 16 requests batched together](docs/demo.gif)

![Throughput vs concurrent clients](bench/results/throughput.png)

## New in v2: chunked prefill, paged vs naive memory, prefix caching

Suggested by readers of my first post. Details and the plain-language version in [docs/MILESTONES.md](docs/MILESTONES.md#v2-ideas-from-linkedin-comments). Numbers below: free Colab NVIDIA T4, 32 concurrent users.

- **Chunked prefill** (`CHUNK_SIZE=256`): a long pasted document is read 256 tokens per step, so everyone else keeps getting words. Pauses between two words: p95 **196 to 97 ms**, worst **797 to 236 ms**.
- **Paged vs naive KV memory** (`KV_POLICY`): with the same 0.25 GB, reserving 2,048 tokens per request fits **5** conversations at once and on average only 21% of that memory holds real tokens; paged fits **all 32** and uses 98%. Throughput 151 to 411 tokens/s.
- **Prefix caching** (`PREFIX_CACHING=1`): a system prompt shared by every request is stored once. In this test about 92% of every prompt is that shared system prompt, so it is a best case: 95% of prompt tokens came from the cache, median time to first token **1.3 s to 124 ms**, throughput **411 to 488 tokens/s**.

![Chunked prefill removes the long freezes](bench/results/chunked_stalls_t4.png)

![KV memory: conversations that fit and memory used](bench/results/memory_t4.png)

| Chunk size | Tokens/s | p50 TTFT | p95 TTFT | p95 pause | p99 pause | Worst pause |
|---|---:|---:|---:|---:|---:|---:|
| Off | 404 | 263 ms | 2.1 s | 196 ms | 264 ms | 797 ms |
| 128 | 348 | 845 ms | 4.9 s | **90 ms** | **108 ms** | **118 ms** |
| 256 | 381 | 476 ms | 3.2 s | 97 ms | 128 ms | 236 ms |
| 512 | 395 | 363 ms | 2.6 s | 131 ms | 158 ms | 183 ms |

Chunking is a dial, not a free win. Smaller chunks give smoother streams, but every step now carries some prompt work, so the first token comes later and throughput drops (by 5% at 256). Part of that cost is because here the prompt chunk and the decode tokens still run as two forward passes; vLLM runs them in one. Every 4th request pastes a ~1,200-token document; 192 requests per setting.

| KV memory policy | Conversations at once (peak) | Memory holding real tokens (average) | Tokens/s | p50 TTFT | p95 TTFT |
|---|---:|---:|---:|---:|---:|
| Reserve 2,048 tokens each | 5 | 21% | 151 | 23.5 s | 29.4 s |
| Reserve prompt + max_tokens | 14 | 52% | 296 | 6.8 s | 9.2 s |
| Paged | 32 | 98% | 411 | 1.3 s | 2.0 s |
| **Paged + prefix caching** | **32** | **255%** | **488** | **124 ms** | **935 ms** |

Same 0.25 GB of KV cache and same 96 customer-support chats (a shared ~290-token system prompt, replies end at the model's own stop token, up to 512). 32 is every user in the test, so paged would fit more. Over 100% means one stored copy of the system prompt serves many conversations. The system prompt is about 92% of every prompt here, so the prefix caching row is a best case.

[Chunked CSV](bench/results/chunked_t4.csv), [memory CSV](bench/results/memory_t4.csv), [trade-off chart](bench/results/chunked_tradeoff_t4.png). The same runs on the MacBook: [chunked](bench/results/chunked_mps.csv), [memory](bench/results/memory_mps.csv).

## What is inside

| Piece | File | What it does |
|---|---|---|
| Model | [minivllm/model.py](minivllm/model.py) | Llama forward pass by hand: RMSNorm, rotary embeddings, grouped-query attention, SwiGLU MLP. Matches Hugging Face's output to 1e-4 (tested). |
| Paged KV cache | [minivllm/kv_cache.py](minivllm/kv_cache.py) | One pool of 16-token blocks. Each sequence has a block table; blocks are handed out on demand and returned the moment a request ends (the PagedAttention idea). Reference-counted blocks with prefix hashes for prefix caching. |
| Schedulers | [minivllm/scheduler.py](minivllm/scheduler.py) | No batching, static batching and continuous batching, plus preemption when the cache is full, chunked prefill and naive memory policies for comparison. |
| Engine | [minivllm/engine.py](minivllm/engine.py) | Runs scheduler steps on a background thread and streams each token to its request's `asyncio.Queue`. |
| Server | [server/app.py](server/app.py) | FastAPI: `/v1/completions` and `/v1/chat/completions` with Server-Sent Events streaming, `/stats`, client-disconnect handling. |
| Chat demo | [web/index.html](web/index.html) | One HTML file, no build step. Live engine stats and a button that fires 16 requests at once. |
| Benchmark | [bench/](bench/) | Streaming load generator, benchmark runner, micro-benchmarks and charts. |

New to these ideas? Start with [docs/EXPLAINED.md](docs/EXPLAINED.md) (plain language, plus 19 interview questions with answers) and [docs/MILESTONES.md](docs/MILESTONES.md) (how it was built, one idea at a time).

## Results

All numbers: TinyLlama-1.1B-Chat, fp16, PyTorch MPS on a MacBook Air M3 (8-core CPU, 10-core GPU, 24 GB). Client and server on the same machine. Every request asks for a random 16 to 192 output tokens (seeded, `ignore_eos` so lengths are exact), so every mode gets exactly the same work.

### Sustained load: 32 clients, 192 requests

| | Tokens/s | p50 TTFT | p95 TTFT | p95 latency | Mean decode batch |
|---|---:|---:|---:|---:|---:|
| No batching | ~35 | | | | 1 |
| Static batching | 378 | 2.8 s | 7.5 s | 14.1 s | 17.4 |
| **Continuous batching** | **452** | **153 ms** | **616 ms** | **12.0 s** | **26.4** |

No batching is flat at 35 tokens/s at every load from 1 to 16 clients (one sequence per step whatever the queue), so it was not run at 32 clients where it would take 10 minutes. [Raw CSV](bench/results/mps_sustained.csv).

### Sweep over concurrency

`max(8, 2 x clients)` requests per level.

| Clients | No batching tok/s | Static tok/s | Continuous tok/s | Static p95 TTFT | Continuous p95 TTFT | Static p95 latency | Continuous p95 latency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35.2 | 32.9 | **34.7** | 150 ms | **93 ms** | 4.62 s | **4.59 s** |
| 2 | 35.2 | 57.2 | **63.5** | 1.0 s | **153 ms** | 5.33 s | **4.91 s** |
| 4 | 34.9 | 93.9 | **104.7** | 1.4 s | **203 ms** | 6.24 s | **5.13 s** |
| 8 | 35.0 | 161.6 | **175.2** | 3.1 s | **274 ms** | 7.05 s | **5.67 s** |
| 16 | 34.9 | 255.7 | **263.7** | 3.9 s | **404 ms** | 8.08 s | **7.53 s** |
| 32 | not run | 358.2 | **399.3** | 6.9 s | **706 ms** | 12.04 s | **10.46 s** |

![p95 time to first token](bench/results/ttft_p95.png)
![p95 latency](bench/results/latency_p95.png)

[Raw CSV](bench/results/mps.csv), [run settings](bench/results/mps_meta.json).

### Why these numbers look the way they do

![Throughput vs batch size](bench/results/batch_size.png)

- **Batching is nearly free during decode.** Each decode step reads all 2.2 GB of weights from memory, whether it serves 1 sequence or 32. A step for 32 costs 1.8x a step for 1, so tokens/s goes up 18x. That is the whole reason both batching modes crush no batching.
- **The big win of continuous over static is waiting time, not throughput.** With static batching a new request waits for the whole current group to finish, so p95 time to first token is seconds. With continuous batching it joins at the next step: 616 ms at 32 clients, and most of that is other requests' prefills.
- **The throughput gap is smaller (+20%) on this GPU.** Continuous keeps the batch fuller (26 vs 17 sequences per step) but on an M3 the step cost keeps rising above ~16 sequences (54 ms at 32), so fuller batches pay back less than on a datacenter GPU.
- **The trade-off:** continuous batching streams each token a bit slower once started (62 ms vs 49 ms between tokens at 32 clients), because its steps are bigger and new prompts' prefills run between decode steps. vLLM's chunked prefill exists to smooth exactly this.

### The KV cache

![KV cache on vs off](bench/results/kv_cache.png)

Without a cache, generating token N means recomputing all N tokens: 394 ms per token at length 481. With the cache it stays at 28 ms. TinyLlama needs 22.5 KB of cache per token, so the default 1 GB pool holds about 47,000 tokens.

## Things I found along the way

1. **The KV cache read was the slowest part of a big batch.** Profiling one decode step at batch 32 showed reading K/V out of the paged pool with fancy indexing (`k[token_slots]`) took 22 ms per step on MPS. The same gather with `index_select` on a flat index takes 4 ms. Batch-32 decode went from 435 to 592 tokens/s.
2. **Static batching looked worse than it is.** My first static scheduler started a group with whoever was waiting, often a single request, because the other clients' next requests arrived a few milliseconds later. It now waits up to 50 ms for its group to fill (the timer starts when the previous group ends, a lesson from [my dynamic batching project](https://github.com/msm31306/dynamic-batching-server)). In a quick test at 4 clients the mean group size went from 1.9 to 3.5, and every comparison above is against that fairer baseline.
3. **A browser cannot show a batch of 16.** Browsers open at most 6 connections per site over HTTP/1.1, so the demo's "16 requests" button calls `/demo/burst`, which fires them from inside the server.
4. **Streaming text one token at a time breaks words.** Tokens are word pieces, the tokenizer handles spaces between them, and one emoji can span several tokens. The server decodes the whole reply each time and sends only the new suffix, holding back a half-finished character.

## Run it

Python 3.11+. The first start downloads TinyLlama (2.2 GB) into `.cache/hf` inside the project.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export HF_HOME=$PWD/.cache/hf

uvicorn server.app:app --port 8000
```

Then open http://localhost:8000 for the chat, or:

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about GPUs"}], "stream": true}'
```

```bash
curl localhost:8000/stats
```

Settings (environment variables): `SCHEDULER` (`continuous`, `static` or `none`), `MAX_BATCH_SIZE` (32), `KV_CACHE_GB` (1.0), `CHUNK_SIZE` (0 = off, try 256), `PREFIX_CACHING` (0 or 1), `KV_POLICY` (`paged`, or the baselines `reserve` and `max_len`), `MODEL` (any Llama-architecture repo on the Hugging Face Hub or a local folder), `DEVICE` (`auto`, `mps`, `cuda`, `cpu`), `DTYPE` (`float16`).

Tests (44, about 3 seconds, no download needed):

```bash
python -m pytest -q
```

They check that the model matches Hugging Face for prefill, step-by-step decode, padded batches and scattered cache blocks; that all three schedulers produce exactly the same tokens as running each request alone; that continuous batching lets a request join a running batch and static does not; that preemption on a full cache still gives correct output; that finished and aborted requests free all their memory; and that with chunked prefill (any chunk size) and prefix caching (shared, recycled and preempted blocks) the tests produce exactly the same tokens. The tests run in fp32 on the CPU; in fp16 on a GPU, different batch shapes can round slightly differently, so long greedy replies can occasionally differ.

Benchmarks (about 12 minutes; the laptop rests between runs):

```bash
./bench.sh
```

On a free Colab T4 GPU: open [bench/colab_t4.ipynb](bench/colab_t4.ipynb) and run all. The v2 benchmarks: [bench/colab_t4_v2.ipynb](bench/colab_t4_v2.ipynb), or locally:

```bash
python -m bench.run_chunked --chunks 0 128 256 512
python -m bench.run_memory
python -m bench.plot_v2 --tag mps --device "Apple M3"
```

## Layout

```
minivllm/
  model.py       Llama from scratch (reads the paged KV cache)
  kv_cache.py    block allocator, paged KV cache, per-step BatchLayout
  scheduler.py   no batching, static and continuous schedulers, preemption
  sequence.py    request state and sampling settings
  sampling.py    greedy, temperature and top-p per row
  engine.py      step loop, background thread, token streams
server/app.py    FastAPI + SSE
web/index.html   chat demo
bench/
  loadgen.py     closed-loop streaming load generator
  run_bench.py   one server per scheduler, interleaved runs, CSV
  run_chunked.py v2: mixed long/short prompts, chunked prefill on vs off
  run_memory.py  v2: KV memory policies and prefix caching, same memory budget
  microbench.py  KV cache on/off, step time vs batch size
  plot.py        CSV -> charts (plot_v2.py for v2)
  colab_t4.ipynb the same on an NVIDIA T4 (colab_t4_v2.ipynb for v2)
tests/           pytest suite
docs/            EXPLAINED.md, MILESTONES.md, demo GIF
```

## Limits and what I would do next

- **No custom kernels.** Attention reads the paged cache with a PyTorch gather, which copies it every step. vLLM uses a fused paged-attention kernel that reads blocks in place. That, plus CUDA graphs to cut per-step Python overhead, is the next big speed-up.
- **Chunked prefill runs as a separate pass.** Each step runs the prompt chunk and the decode tokens as two forward passes, so the weights are read twice. vLLM puts both in one pass, which hides most of chunking's cost.
- **Prefix caching uses Python's `hash`.** Fine for a demo; a collision would reuse the wrong blocks, so production systems use a strong hash.
- **One laptop.** Fanless, so heat can slow later runs (modes are interleaved and rotated to spread that out); load generator on the same machine; closed-loop load. Small request counts at low concurrency make the p95 columns noisy.
- **Small model.** TinyLlama's answers are often wrong. The point is the serving system, which runs any Llama-architecture checkpoint unchanged.
