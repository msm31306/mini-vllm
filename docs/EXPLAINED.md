# Mini vLLM, explained

Plain-language explanation of every idea in this project, then interview questions with answers.

## How an LLM writes text

A language model does one thing: given some tokens (pieces of words), it scores every possible next token. To write a reply you:

1. **Prefill:** run the whole prompt through the model once. Out comes the first reply token.
2. **Decode:** feed that token back in, get the next one, repeat until the model emits an end token or you hit `max_tokens`.

So a 200-token reply is 1 prefill plus 199 decode steps. Prefill is one big parallel computation. Decode is many tiny sequential ones, and that is where almost all the time goes.

## The KV cache

Inside every layer, each token produces a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what do I pass on?"). A new token compares its query against the keys of all earlier tokens and mixes their values.

The keys and values of earlier tokens never change. So instead of recomputing them every step, we compute each token's K and V once and store them: the **KV cache**. Each decode step then only processes one new token.

Measured here: without the cache the 481st token took 394 ms; with it, 28 ms. Without a cache, cost grows with length; with it, it stays flat.

The price is memory. For TinyLlama each token needs 22 layers x 2 (K and V) x 4 heads x 64 numbers x 2 bytes = **22.5 KB**. A 2,000-token conversation holds 45 MB of cache.

## Why the cache is paged

The simple way to store the cache is to reserve room for the maximum length (2,048 tokens) for every request. But most replies are much shorter, so most of that memory sits empty, and fewer requests fit at once.

vLLM borrowed the idea of **pages** from operating systems:

- One big pool of memory is cut into **blocks** of 16 tokens.
- Each sequence has a **block table**, a list like `[7, 2, 31]` meaning "my tokens 0-15 are in block 7, 16-31 in block 2, 32-47 in block 31".
- A new block is handed out only when the last one is full. Waste is at most 15 slots per sequence.
- When a request finishes, its blocks go back to the free list right away.

In this code a token's address in the pool is `block_id * 16 + offset`. Before each step we build `slot_mapping` (where to write the new tokens' K/V) and `token_slots` (where to read every token of each sequence), and the attention reads through them.

Real vLLM does the reading inside a custom GPU kernel. Here it is a PyTorch gather (`index_select`), which copies each sequence's K/V into one dense tensor every step. Profiling showed this copy was the biggest cost at large batches: written as `k[token_slots]` it took 22 ms per step at batch 32; `index_select` on a flat index does the same in 4 ms.

How much this matters, measured (0.25 GB of cache, 32 chat users on a Colab T4): reserving 2,048 tokens per request lets only 5 conversations run at once and on average only 21% of the reserved memory holds a token. Paged, all 32 run and 98% of the memory is used. Run `python -m bench.run_memory` to repeat it.

## Prefix caching: store the shared start once

Chat apps usually send the same instructions (the system prompt) in front of every question. Those tokens produce the same keys and values every time, so there is no reason to compute or store them twice.

- Every full block gets a fingerprint: a hash of its tokens and of all tokens before it.
- When a new request arrives, the scheduler walks its prompt block by block and looks each fingerprint up. Every hit is a block it can reuse: no compute, no new memory.
- Blocks are reference-counted. When nobody uses a block any more, it keeps its contents and stays findable until the memory is needed for something else (least recently used goes first).

With a ~290-token system prompt shared by 32 users, 95% of prompt tokens were found in the cache and the median wait for the first word dropped from 1.3 s to 124 ms on a T4. That is a best case, since the shared system prompt is about 92% of every prompt there.

## Chunked prefill: don't freeze everyone for one long prompt

Each step does the prefill of newly arrived prompts and then one decode token for everyone already running. A 1,200-token pasted document makes that step long, and every running reply freezes until it ends.

Chunked prefill gives each step a budget, for example 256 prompt tokens. A long prompt is read over several steps, and every one of those steps still gives the running replies their next token. The freeze is gone; the price is that the long prompt waits a few more steps for its own first word and some steps get a bit slower. Measured on a T4 with 32 users and chunks of 256: the worst pause between two words dropped from 797 ms to 236 ms, while the median first word went from 263 ms to 476 ms.

## Why batching makes decode nearly free

During decode the model processes a single token per sequence, but it still has to read **all 2.2 GB of weights** from memory to do it. Reading the weights takes far longer than the math. The GPU is mostly waiting on memory.

If 32 sequences share one step, the weights are read once and used 32 times. Measured here: a step for 1 sequence takes 30 ms, a step for 32 takes 54 ms. That is 32 tokens for 1.8 times the cost of 1: **18x more tokens per second**.

## Static vs continuous batching

The bus analogy from my previous project, now for long trips:

- **No batching:** a taxi. One passenger per trip; everyone else waits in line.
- **Static batching:** a bus that leaves with a group and does not come back until the passenger going furthest has arrived. Someone getting off after 1 stop leaves an empty seat for the rest of the trip, and people at the station wait for the bus to return.
- **Continuous batching:** a bus that never stops running. At every stop people get off and the people waiting get on immediately.

Replies have very different lengths (one is 20 tokens, another 500), so this matters a lot. With static batching every request in a group waits for the longest one, and newcomers wait for the whole group. With continuous batching the scheduler decides again at every decode step.

In code ([minivllm/scheduler.py](../minivllm/scheduler.py)), each step:

1. Make sure every running sequence has a cache slot for its next token (maybe allocating a new block).
2. If there is a free row and enough free blocks, move waiting requests in and prefill them.
3. Decode one token for every running sequence.
4. Remove the ones that finished and free their blocks.

## Preemption

Continuous batching lets in as many requests as fit. But running sequences keep growing, and the cache can fill up. Then the scheduler **preempts** the newest sequence: frees its blocks and puts it back at the front of the queue. When there is room again, its prompt plus the tokens it already generated are recomputed in one prefill and it carries on. The user sees a short pause, never wrong text. `test_preemption_when_cache_is_full_keeps_outputs_correct` checks exactly that.

## Streaming

Without streaming the user stares at a blank screen until the whole reply is done. With streaming they see the first word after the prefill (tens of milliseconds) and the rest appears as it is generated.

The server uses **Server-Sent Events**: one long HTTP response where each new token is written as a line `data: {...}`. The browser reads them as they arrive.

The engine runs on a background thread so the GPU keeps working while the web server handles HTTP. Tokens cross from that thread to the web server's event loop with `loop.call_soon_threadsafe`, each into the request's own `asyncio.Queue`.

## How to read the benchmark

- **Throughput (tokens/s):** total output tokens divided by wall time. What the operator pays for.
- **TTFT (time to first token):** how long until the first word appears. What the user feels.
- **p95 latency:** 95% of requests finished faster than this. The slow tail that users complain about.

---

## Likely interview questions

**1. What is the KV cache and why is it needed?**
Attention needs the keys and values of all earlier tokens. They don't change, so we store them instead of recomputing them. That turns each decode step from processing the whole sequence into processing one token. Measured here: 394 ms vs 28 ms per token at length 481.

**2. How much memory does the KV cache need?**
`2 x layers x kv_heads x head_dim x bytes` per token. TinyLlama: 2 x 22 x 4 x 64 x 2 = 22.5 KB per token. Llama-2-7B without grouped-query attention: 2 x 32 x 32 x 128 x 2 = 512 KB per token, so a 4,000-token request needs 2 GB. That is why KV cache memory, not compute, usually limits how many requests a server can run at once.

**3. What is grouped-query attention?**
Several query heads share one key/value head. TinyLlama has 32 query heads and 4 KV heads, so the cache is 8 times smaller than with one KV head per query head, with little quality loss. In my attention code I fold the 8 query heads of a group into one dimension so the 4 KV heads are never copied 8 times.

**4. What problem does PagedAttention solve?**
Memory waste. Reserving max length per request wastes most of the cache (vLLM's paper measured 60-80% waste in earlier systems). Paging allocates 16-token blocks on demand from a shared pool, so waste is at most one partly-filled block per request and more requests fit at once. It also makes freeing and sharing memory simple.

**5. Static vs continuous batching?**
Static runs a group until its longest request finishes; nobody joins mid-way. Continuous re-plans at every decode step: finished requests leave and waiting ones join immediately. With uneven output lengths, continuous keeps the batch full and new requests don't wait for a whole group.

**6. Why is decoding memory-bound, and what follows from that?**
Each decode step does little math per weight (one token per sequence) but must read every weight. So time per step is set by memory bandwidth, not compute, and adding more sequences to the step is almost free until the batch is large. That is the whole case for batching LLM inference.

**7. What is the difference between prefill and decode?**
Prefill processes all prompt tokens at once: lots of parallel math, compute-bound, sets the time to first token. Decode produces one token per step: memory-bound, sets the streaming speed. Production systems (vLLM, SGLang) schedule them differently, for example by splitting long prefills into chunks so they don't stall everyone's decode.

**8. What happens when the KV cache is full?**
Here: preempt the newest sequence, free its blocks, recompute it later. The other option vLLM supports is swapping its blocks to CPU memory and back. Recompute is simpler and cheap when prompts are short, and with prefix caching on, the freed blocks often still hold its prompt when it comes back.

**9. How does streaming work, and what goes wrong with it?**
Server-Sent Events over one HTTP response. Two traps: decoding tokens one at a time breaks multi-byte characters and word spacing (so I decode the whole reply and send only the new suffix), and if the client disconnects you must stop generating or you waste GPU time on nobody (the request is aborted and its blocks freed).

**10. How did you check that your model is correct?**
A test builds a small random Llama with Hugging Face `transformers`, copies the weights into my model and checks the scores match to 1e-4, for a prefill, for token-by-token decode across block boundaries, for a padded batch of different lengths, and with blocks scattered randomly in the pool. Another test checks that every batching mode produces exactly the same tokens as running each request alone.

**11. What would you do next to make it faster?**
A fused paged-attention kernel (FlashAttention / FlashInfer style) instead of gathering the cache with indexing; CUDA graphs to cut Python and kernel-launch overhead per step; running the prefill chunk and the decode tokens in one forward pass instead of two; quantized weights (int8/int4) since decode is memory-bound; speculative decoding.

**12. How would you scale this beyond one GPU?**
For a model that fits on one GPU: run replicas behind a load balancer that routes by queue length or KV cache usage. For a model that doesn't fit: tensor parallelism (split each matrix across GPUs) or pipeline parallelism (split layers across GPUs).

**13. Why does the benchmark use `ignore_eos`?**
So every request generates exactly the length it asked for. Otherwise the three modes could produce different lengths (sampling) and the comparison would not be like-for-like. With greedy decoding all modes produce the same tokens anyway, which the tests check.

**14. What are the limits of your benchmark?**
One laptop, fanless, so heat can slow later runs (mitigated by interleaving modes and resting between runs). Client and server share the machine. Closed-loop load (a client waits for its answer before sending again), which is gentler than real traffic arriving at a fixed rate. Small request counts at low concurrency make p95 noisy.

**15. Tell me about a performance problem you found.**
At batch 32 a decode step took 74 ms, but the matrix multiplications alone took about 37 ms. Timing the pieces of one layer showed that reading K/V out of the paged pool with fancy indexing (`k[token_slots]`) cost 22 ms per step. `index_select` on a flattened index does the same gather in 4 ms on Apple's GPU. Step time dropped to 54 ms and batch-32 throughput went from 435 to 592 tokens/s. Lesson: measure each part before optimizing, and the same operation can have very different speed depending on how you express it.

**16. What is chunked prefill and what does it cost?**
A per-step budget of prompt tokens, so a long prompt is processed over several steps while running sequences keep decoding. It cuts the pauses between tokens (on a T4 with chunks of 256: p95 196 to 97 ms, worst 797 to 236 ms). The cost: more steps carry prompt work, so the first token arrives later (median 263 to 476 ms) and throughput drops a little (5%) unless prefill and decode share one forward pass. Smaller chunks mean smoother streams and a later first token; the chunk size is the dial.

**17. How does prefix caching work, and why is it safe?**
Each full block is identified by a hash of its tokens and of everything before it, so equal hashes mean equal keys and values. A new request reuses every leading block whose hash is already cached and increments its reference count. Only full blocks are shared and nobody writes into a full block again, so no copy-on-write is needed. At least one prompt token is always computed so there are logits to sample from.

**18. Why compare against reserving memory up front?**
Because that is what a simple server does: allocate room for the longest possible reply. Measured with the same 0.25 GB: 5 conversations fit when reserving 2,048 tokens each, 14 when reserving prompt plus max_tokens, 32 (every user) with paging. Reserved-but-empty memory was 79% and 48% in the first two cases (Colab T4).

**19. What can go wrong with prefix caching?**
Cached blocks take memory, so they must be recyclable (LRU here). A hash collision would silently reuse the wrong blocks; production systems use a strong hash for this. It only helps when prompts share an exact token prefix, so anything that differs early (a timestamp at the top of a system prompt) defeats it.
