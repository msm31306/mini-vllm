"""Greedy output of our model vs Hugging Face transformers on a real checkpoint.

    python -m bench.check_hf_match --model Qwen/Qwen2.5-1.5B-Instruct --dtype float32

fp32: the token ids must be identical. fp16/bf16: rounding can flip a near-tie,
so the script reports where the first difference is and how close the top two
candidates were there (a small margin means a tie, not a bug). It also checks
our logits for NaN/inf at every step.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from minivllm.engine import resolve_model_path
from minivllm.kv_cache import PagedKVCache
from minivllm.model import load_model

PROMPTS = [
    "What does functools.lru_cache do in Python?",
    "Explain the difference between a list and a tuple.",
    "Write a Python function that reverses a string.",
    "What is the global interpreter lock?",
    "How do I read a file line by line in Python?",
]


def ours_greedy(model, prompt_ids, n, device, dtype):
    cache = PagedKVCache.for_model(model.cfg, 256, 16, device, dtype)
    table: list[int] = []
    ids = list(prompt_ids)
    out, bad = [], False
    new, start = ids, 0
    for _ in range(n):
        cache.ensure_capacity(table, len(ids))
        logits = model(cache, cache.build_layout([new], [start], [table]))[0]
        bad |= not torch.isfinite(logits).all().item()
        tok = int(logits.argmax())
        out.append(tok)
        start, new = len(ids), [tok]
        ids.append(tok)
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--tokens", type=int, default=64)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, args.dtype)
    path = resolve_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    ours = load_model(path, args.device, dtype)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(args.device).eval()

    results = []
    for p in PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False).input_ids
        mine, bad = ours_greedy(ours, ids, args.tokens, args.device, dtype)
        with torch.no_grad():
            gen = hf.generate(torch.tensor([ids], device=args.device), max_new_tokens=args.tokens,
                              min_new_tokens=args.tokens, do_sample=False, repetition_penalty=1.0,
                              top_k=None, top_p=None, temperature=None)
        theirs = gen[0, len(ids):].tolist()
        first = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), None)
        row = {"prompt": p, "match": first is None, "first_diff": first, "nan_or_inf": bad}
        if first is not None:
            with torch.no_grad():
                logits = hf(torch.tensor([ids + theirs[:first]], device=args.device)).logits[0, -1].float()
            top2 = logits.topk(2).values.tolist()
            row["hf_top2_margin"] = round(top2[0] - top2[1], 4)
        results.append(row)
        print(json.dumps(row))

    summary = {"model": args.model, "dtype": args.dtype, "device": args.device, "tokens": args.tokens,
               "all_match": all(r["match"] for r in results), "any_nan": any(r["nan_or_inf"] for r in results)}
    print(json.dumps(summary))
    sys.exit(0 if summary["all_match"] or args.dtype != "float32" else 1)


if __name__ == "__main__":
    main()
