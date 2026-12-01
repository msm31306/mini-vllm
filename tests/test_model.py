"""Our from-scratch model + paged KV cache must match Hugging Face exactly (fp32, CPU)."""

import torch

from minivllm.kv_cache import PagedKVCache


def make_cache(model, num_blocks=64, block_size=4):
    return PagedKVCache.for_model(model.cfg, num_blocks, block_size, "cpu", torch.float32)


def hf_last_logits(hf, ids):
    with torch.no_grad():
        return hf(torch.tensor([ids])).logits[0, -1]


def test_prefill_matches_huggingface(hf_and_ours):
    hf, ours = hf_and_ours
    ids = [5, 17, 3, 99, 42, 7, 8, 1, 64]
    cache = make_cache(ours)
    table = []
    cache.ensure_capacity(table, len(ids))
    logits = ours(cache, cache.build_layout([ids], [0], [table]))[0]
    torch.testing.assert_close(logits, hf_last_logits(hf, ids), atol=1e-4, rtol=1e-4)


def test_decode_with_cache_matches_full_recompute(hf_and_ours):
    """Feed the prompt, then one token at a time across several block boundaries."""
    hf, ours = hf_and_ours
    ids = [5, 17, 3]
    cache = make_cache(ours)
    table = []
    cache.ensure_capacity(table, len(ids))
    ours(cache, cache.build_layout([ids], [0], [table]))
    for tok in [11, 12, 13, 14, 15, 16, 17, 18, 19]:
        cache.ensure_capacity(table, len(ids) + 1)
        logits = ours(cache, cache.build_layout([[tok]], [len(ids)], [table]))[0]
        ids.append(tok)
        torch.testing.assert_close(logits, hf_last_logits(hf, ids), atol=1e-4, rtol=1e-4)


def test_batched_rows_of_different_lengths_are_independent(hf_and_ours):
    """A padded batch must give each row the same answer as running it alone."""
    hf, ours = hf_and_ours
    prompts = [[1, 2, 3, 4, 5, 6, 7], [9], [20, 21, 22, 23]]
    cache = make_cache(ours)
    tables = []
    for p in prompts:
        t = []
        cache.ensure_capacity(t, len(p))
        tables.append(t)
    logits = ours(cache, cache.build_layout(prompts, [0, 0, 0], tables))
    for i, p in enumerate(prompts):
        torch.testing.assert_close(logits[i], hf_last_logits(hf, p), atol=1e-4, rtol=1e-4)

    # Then one decode step for all three rows at once (different positions).
    nxt = [[30], [31], [32]]
    for t, p in zip(tables, prompts):
        cache.ensure_capacity(t, len(p) + 1)
    logits = ours(cache, cache.build_layout(nxt, [len(p) for p in prompts], tables))
    for i, p in enumerate(prompts):
        torch.testing.assert_close(logits[i], hf_last_logits(hf, p + nxt[i]), atol=1e-4, rtol=1e-4)


def test_blocks_are_not_contiguous(hf_and_ours):
    """Paging means a sequence's blocks can be anywhere in the pool."""
    hf, ours = hf_and_ours
    cache = make_cache(ours)
    ids = list(range(10, 20))
    table = [9, 3, 30]  # scattered, out of order
    logits = ours(cache, cache.build_layout([ids], [0], [table]))[0]
    torch.testing.assert_close(logits, hf_last_logits(hf, ids), atol=1e-4, rtol=1e-4)
