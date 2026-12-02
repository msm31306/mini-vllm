"""Charts for v2: chunked prefill and KV memory policies.

python -m bench.plot_v2 --tag t4     # reads chunked_t4.csv and memory_t4.csv
"""

from __future__ import annotations

import argparse
import csv

from bench.plot import COLORS, INK, MUTED, SURFACE, plt, save
from bench.run_bench import RESULTS

OFF, ON = COLORS["static"], COLORS["continuous"]
POLICY_LABELS = {
    "max_len": "Reserve 2048\ntokens each",
    "reserve": "Reserve prompt\n+ max_tokens",
    "paged": "Paged\n(on demand)",
    "prefix": "Paged + prefix\ncaching",
}
POLICY_COLORS = {"max_len": "#b9b8b3", "reserve": OFF, "paged": ON, "prefix": COLORS["none"]}


def read(name: str) -> list[dict]:
    with open(RESULTS / name) as f:
        return [{k: (v if k == "policy" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=10, color=MUTED)


def label_bars(ax, bars, texts):
    for bar, t in zip(bars, texts):
        ax.annotate(t, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5, color=INK)  # fmt: skip


def chunk_label(c: float) -> str:
    return "No chunking" if c == 0 else f"Chunks of {int(c)}"


def chunked_charts(rows: list[dict], device: str, tag: str) -> None:
    off = next(r for r in rows if r["chunk_size"] == 0)
    on = [r for r in rows if r["chunk_size"] > 0]
    main = next((r for r in on if r["chunk_size"] == 256), on[0])

    # 1. The stalls: gaps between tokens, off vs the main chunk size.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    metrics = [("itl_p95_ms", "p95"), ("itl_p99_ms", "p99"), ("itl_max_ms", "worst")]
    x = range(len(metrics))
    w = 0.38
    for i, (r, color) in enumerate([(off, OFF), (main, ON)]):
        vals = [r[m] for m, _ in metrics]
        bars = ax.bar([j + (i - 0.5) * w for j in x], vals, w, color=color, label=chunk_label(r["chunk_size"]),
                      edgecolor=SURFACE, linewidth=1.5)  # fmt: skip
        label_bars(ax, bars, [f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.0f} ms" for v in vals])
    ax.set_xticks(list(x), [lbl for _, lbl in metrics])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Pause between two tokens of a reply (ms)")
    ax.set_title("Chunked prefill removes the long freezes", pad=22)
    subtitle(ax, f"32 users, 1 in 4 pastes a ~1,200-token document, {device}")
    ax.legend(loc="upper left")
    ax.set_ylim(0, max(off["itl_max_ms"], main["itl_max_ms"]) * 1.15)
    save(fig, f"chunked_stalls_{tag}.png")

    # 2. The trade-off across chunk sizes.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = [chunk_label(r["chunk_size"]).replace("Chunks of ", "") for r in rows]
    rows_metrics = [("ttft_short_p50_ms", "Short prompts: median wait for first token"),
                    ("ttft_long_p50_ms", "Long prompts: median wait for first token"),
                    ("itl_p99_ms", "p99 pause between tokens")]  # fmt: skip
    colors = [ON, OFF, COLORS["none"]]
    w = 0.26
    for i, ((m, lbl), color) in enumerate(zip(rows_metrics, colors)):
        vals = [r[m] / 1000 for r in rows]
        ax.bar([j + (i - 1) * w for j in range(len(rows))], vals, w, color=color, label=lbl,
               edgecolor=SURFACE, linewidth=1.2)  # fmt: skip
    ax.set_xticks(range(len(rows)), labels)
    ax.set_xlabel("Prompt tokens per step (chunk size)")
    ax.set_ylabel("Seconds")
    ax.grid(axis="x", visible=False)
    tps = ", ".join(f"{int(r['tokens_per_s'])}" for r in rows)
    ax.set_title("Chunk size is a dial: smoother streams vs first token", pad=22)
    subtitle(ax, f"Throughput (tok/s): {tps}")
    top = max(max(r[m] for r in rows) for m, _ in rows_metrics) / 1000
    ax.set_ylim(0, top * 1.45)
    ax.legend(loc="upper left", fontsize=9, ncol=1)
    save(fig, f"chunked_tradeoff_{tag}.png")


def memory_charts(rows: list[dict], device: str, tag: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    names = [r["policy"] for r in rows]
    labels = [POLICY_LABELS[n] for n in names]
    colors = [POLICY_COLORS[n] for n in names]

    ax = axes[0]
    vals = [r["peak_running"] for r in rows]
    bars = ax.bar(labels, vals, color=colors, edgecolor=SURFACE, linewidth=1.5)
    label_bars(ax, bars, [f"{v:.0f}" for v in vals])
    ax.set_ylim(0, 32 * 1.15)
    ax.axhline(32, color=MUTED, lw=1, ls="--")
    ax.set_ylabel("Conversations running at once (peak)")
    ax.set_title("Same memory, more conversations", pad=22)
    subtitle(ax, f"{rows[0]['kv_gb']:g} GB of KV cache, 32 users, {device}")
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    vals = [r["kv_utilization"] * 100 for r in rows]
    bars = ax.bar(labels, vals, color=colors, edgecolor=SURFACE, linewidth=1.5)
    label_bars(ax, bars, [f"{v:.0f}%" for v in vals])
    ax.axhline(100, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("Tokens stored per reserved slot (%)")
    ax.set_title("Memory actually used", pad=22)
    subtitle(ax, "Over 100%: the shared system prompt is stored once")
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="x", visible=False)
    save(fig, f"memory_{tag}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t4")
    ap.add_argument("--device", default="NVIDIA T4")
    args = ap.parse_args()
    for name, fn in [(f"chunked_{args.tag}.csv", chunked_charts), (f"memory_{args.tag}.csv", memory_charts)]:
        if (RESULTS / name).exists():
            fn(read(name), args.device, args.tag)
        else:
            print("missing", RESULTS / name)


if __name__ == "__main__":
    main()
