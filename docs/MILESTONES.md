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

---

# v2: ideas from LinkedIn comments

After I posted v1, two people suggested next steps: chunked prefill, and a vLLM-style paged KV cache. The cache was already paged (milestone 2), so I measured what paging buys against the naive approach and built prefix caching on top of it.

## 7. Chunked prefill

**Files:** [minivllm/scheduler.py](../minivllm/scheduler.py), [minivllm/engine.py](../minivllm/engine.py), [tests/test_chunked_prefill.py](../tests/test_chunked_prefill.py), [bench/run_chunked.py](../bench/run_chunked.py)

**Plain version.** Before, when someone pasted a long document, the server read the whole document in one step. Everyone else who was in the middle of getting an answer froze until it finished. Now the server reads at most 256 prompt tokens per step, so the long document is read in pieces, and in every step everyone else still gets their next word.

How it works:

- `CHUNK_SIZE` is a budget of prompt tokens per step (0 means off). A sequence remembers how much of its prompt is already in the cache (`num_cached`), so the next step just continues from there.
- A sequence whose chunk does not reach the end of its prompt produces no token that step. Only the last chunk samples the first reply token.
- The cache blocks for the whole prompt are taken when the request is admitted, so a half-read prompt can never run out of room.
- Prompts are packed into rows of at most 128 tokens. Before, one 1,200-token prompt in a batch padded every short prompt next to it to 1,200 tokens. A row can continue the row above it because each layer writes every row's keys and values to the cache before any row reads.

**Proof it is right:** the tests check that chunk sizes 1, 3, 16, 64 and 1000 produce exactly the same tokens as running each request alone, that a running sequence gets a token in every step while a long prompt is being read, and that preemption in the middle still gives correct output.

**What the benchmark showed** (32 users, every 4th one pastes a ~1,200-token document, Colab T4): with chunks of 256 the worst freeze between two words went from 797 ms to 236 ms and the p95 pause from 196 ms to 97 ms. It is a trade-off, not a free win. The first word now arrives later (median 263 ms to 476 ms) and throughput dropped 5%, because more steps carry some prompt work. On the slower Mac the typical gap even got longer, while the worst freeze still fell from 4.4 s to 0.6 s. Chunk size is the dial between the two. vLLM also fuses the chunk and the decode tokens into one forward pass, which reduces that cost; here they are still two passes.

## 8. Paged vs naive KV memory, and prefix caching

**Files:** [minivllm/kv_cache.py](../minivllm/kv_cache.py), [minivllm/scheduler.py](../minivllm/scheduler.py), [tests/test_prefix_cache.py](../tests/test_prefix_cache.py), [bench/run_memory.py](../bench/run_memory.py)

**Plain version, part 1.** Imagine a restaurant that books a table for 12 for every guest because nobody knows how many friends they will bring. Most of the chairs stay empty and the restaurant turns people away. That is reserving the maximum length for each request. Paging is seating people as they arrive and adding chairs only when someone actually shows up.

To measure it, `KV_POLICY` switches between three ways of using the same memory:

- `max_len`: reserve the model's full 2,048 tokens per request (the naive way).
- `reserve`: reserve the prompt plus the `max_tokens` the request asked for.
- `paged`: 16-token blocks handed out as the reply grows (what this project always did).

With 0.25 GB of cache and 32 users on a Colab T4, at most 5 conversations fit at once with `max_len`, 14 with `reserve` and all 32 with `paged`. On average only 21% of the reserved memory held real tokens with `max_len`, 52% with `reserve` and 98% with `paged`. Throughput went from 151 to 296 to 411 tokens/s.

**Plain version, part 2: prefix caching.** Most chat apps send the same long instructions (a "system prompt") before every user question. Without prefix caching the server reads and stores those instructions again for every request. With it, the server notices that the start of a new prompt is identical to one it already has in memory and reuses those blocks.

How it works:

- Each full block gets a fingerprint: a hash of its 16 tokens and of everything before it. Two blocks with the same fingerprint hold exactly the same keys and values.
- Blocks have a reference count. A block used by 5 conversations is stored once and freed only when the last one finishes.
- A block nobody uses keeps its contents and stays findable. When memory runs out, the least recently used one is recycled (LRU).
- Only full blocks are shared and a sequence only writes into its own last block, so a shared block is never written again. At least one token of every prompt is always computed, because the model needs the last token's output to start the reply.

**Proof it is right:** with prefix caching on, every test (fp32 on the CPU) produces exactly the same tokens as with it off, including with chunked prefill, with preemption and with a cache so small that old blocks get recycled.

**What the benchmark showed** (same 32 users, every request starts with the same ~290-token system prompt): 95% of prompt tokens came from the cache, the median wait for the first word went from 1.3 s to 124 ms and throughput went from 411 to 488 tokens/s on the T4. That is a best case: the shared system prompt is about 92% of every prompt in this test. Memory use goes over 100% because one stored copy of the system prompt serves many conversations.
