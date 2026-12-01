# How it was built, one milestone at a time

Each milestone is one idea. Read them in order; each builds on the last.

## 1. A Llama model from scratch

**File:** [minivllm/model.py](../minivllm/model.py)

Hugging Face gives us the trained weights (a 2.2 GB `safetensors` file). Everything that uses them is written by hand in about 200 lines of PyTorch:

- **Embedding:** token id to a vector of 2,048 numbers.
- **22 decoder layers**, each doing attention (tokens look at earlier tokens) then an MLP (each token is processed alone).
- **RMSNorm** before each block keeps the numbers at a stable size.
- **Rotary position embeddings (RoPE):** instead of adding a position vector, each query and key is rotated by an angle that depends on its position, so attention scores depend on the *distance* between tokens.
- **Grouped-query attention:** 32 query heads share 4 key/value heads. That makes the KV cache 8 times smaller.
- **LM head:** turns the last hidden vector into 32,000 scores, one per vocabulary token.

**Proof it is right:** [tests/test_model.py](../tests/test_model.py) builds a tiny random Llama in Hugging Face `transformers`, copies its weights into ours and checks that the output scores match to 4 decimal places.

## 2. A paged KV cache

**File:** [minivllm/kv_cache.py](../minivllm/kv_cache.py)

To predict token 101 the model needs the keys and values of tokens 1 to 100 at every layer. Without a cache it recomputes them every step. The [KV cache chart](../bench/results/kv_cache.png) shows the result: without a cache, time per token grows with length (394 ms at 481 tokens); with it, it stays flat (about 28 ms).

The cache is **paged**, like vLLM's PagedAttention:

- One big pool of memory is cut into blocks of 16 tokens.
- Each sequence has a **block table**: the list of blocks it owns, in order. They do not have to be next to each other.
- A sequence gets a new block only when its last one is full, so at most 15 token slots per sequence are ever wasted. Reserving the maximum length up front would waste most of the memory.

Every forward pass gets a `BatchLayout`: where each new token's key/value is written (`slot_mapping`), where every past token lives (`token_slots`) and which tokens each query may look at (`attn_mask`).

## 3. Three ways to batch

**File:** [minivllm/scheduler.py](../minivllm/scheduler.py)

The scheduler runs before every model step and picks who runs.

- **No batching:** one request at a time. Everyone else waits in line.
- **Static batching:** take a group of requests, run them until the *longest* one is done, then take the next group. Short answers finish early and their rows sit empty; new arrivals wait for the whole group.
- **Continuous batching:** decide again at every step. A finished request leaves right away and a waiting one takes its place on the next step.

Why batching helps at all: one decode step reads all 2.2 GB of weights from memory whatever the batch size, so a step for 32 sequences costs only 1.8 times a step for one ([batch size chart](../bench/results/batch_size.png)).

**Preemption:** if the cache runs out of blocks, the newest sequence is paused, its blocks are freed, and later its prompt plus the tokens it already generated are recomputed in one prefill. A test fills a tiny cache on purpose and checks the outputs are still identical.

## 4. Streaming server and chat demo

**Files:** [minivllm/engine.py](../minivllm/engine.py), [server/app.py](../server/app.py), [web/index.html](../web/index.html)

- The engine loop runs on its **own thread**, so the GPU keeps working while the web server handles HTTP.
- Each request gets an `asyncio.Queue`. The engine thread drops each new token into it with `loop.call_soon_threadsafe`, the only safe way to talk to asyncio from another thread.
- The server sends tokens as **Server-Sent Events** (`data: {...}` lines), in the same shape as the OpenAI API.
- If the browser disconnects, the request is aborted and its cache blocks are freed on the next step.
- Turning tokens back into text one at a time breaks words and emoji, so the server decodes the whole reply each time and sends only the new part.

## 5. Benchmark

**Files:** [bench/loadgen.py](../bench/loadgen.py), [bench/run_bench.py](../bench/run_bench.py), [bench/plot.py](../bench/plot.py)

- Three servers start, one per scheduler. Every mode gets exactly the same seeded list of requests.
- Each request asks for a random length between 16 and 192 tokens (with `ignore_eos`, so lengths are exact). Uneven lengths are the normal case in real traffic and are what hurts static batching.
- Modes are interleaved and their order rotated at each concurrency level, so a fanless laptop heating up does not favour one mode.
- The static baseline is made as fair as possible: it waits up to 50 ms for its group to fill, so it never starts a group of 1 by accident.

## 6. Profiling

At batch 32 a decode step took 74 ms while the matrix multiplications alone took about 37 ms. Timing each piece of a layer showed the culprit: reading K/V from the paged pool with fancy indexing (`k[token_slots]`) cost 22 ms per step on Apple's GPU. Rewriting it as `index_select` on a flat index made it 4 ms. Batch-32 decode went from 435 to 592 tokens/s, and all benchmarks were re-run with the faster code.
