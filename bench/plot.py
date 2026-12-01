"""CSV results -> PNG charts for the README.

python -m bench.plot
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from bench.run_bench import RESULTS  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"continuous": "#2a78d6", "static": "#eb6834", "none": "#1baf7a"}
LABELS = {"continuous": "Continuous batching", "static": "Static batching", "none": "No batching"}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def read(name: str) -> list[dict]:
    with open(RESULTS / name) as f:
        return [{k: (float(v) if k != "mode" else v) for k, v in r.items()} for r in csv.DictReader(f)]


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=200)
    plt.close(fig)
    print("wrote", RESULTS / name)


def by_mode(rows, metric, title, ylabel, name, log=False, fmt="{:.0f}", subtitle=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    levels = sorted({int(r["concurrency"]) for r in rows})
    for mode in ["continuous", "static", "none"]:
        pts = [(int(r["concurrency"]), r[metric]) for r in rows if r["mode"] == mode]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(
            xs,
            ys,
            color=COLORS[mode],
            lw=2,
            marker="o",
            ms=6,
            label=LABELS[mode],
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
        )
        label = fmt(ys[-1]) if callable(fmt) else fmt.format(ys[-1])
        ax.annotate(
            label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10, color=INK
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels, [str(c) for c in levels])
    ax.minorticks_off()
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel("Concurrent clients")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.legend(loc="upper left" if not log else "best")
    save(fig, name)


def kv_cache_chart():
    rows = read("kv_cache.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = [r["seq_len"] for r in rows]
    for key, color, label in [
        ("without_cache_ms", COLORS["static"], "Without KV cache (recompute everything)"),
        ("with_cache_ms", COLORS["continuous"], "With KV cache"),
    ]:
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color=color, lw=2, label=label)
        ax.annotate(
            f"{ys[-1]:.0f} ms", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10
        )
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Sequence length (tokens)")
    ax.set_ylabel("Time to generate the next token (ms)")
    ax.set_title("The KV cache keeps every token equally cheap", pad=22)
    ax.text(
        0,
        1.02,
        "TinyLlama 1.1B, batch of 1, fp16 on Apple M3 GPU (MPS)",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
    )
    ax.legend(loc="upper left")
    save(fig, "kv_cache.png")


def batch_size_chart():
    rows = read("batch_size.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = [str(int(r["batch_size"])) for r in rows]
    tps = [r["tokens_per_s"] for r in rows]
    bars = ax.bar(labels, tps, color=COLORS["continuous"], width=0.6, edgecolor=SURFACE, linewidth=2)
    for bar, r in zip(bars, rows):
        ax.annotate(
            f"{r['tokens_per_s']:.0f} tok/s\n{r['step_ms']:.0f} ms/step",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=MUTED,
        )
    ax.set_ylim(0, max(tps) * 1.22)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Sequences decoded together in one step")
    ax.set_ylabel("Tokens per second")
    step = {int(r["batch_size"]): r["step_ms"] for r in rows}
    ax.set_title(f"A decode step for 32 sequences costs only {step[32] / step[1]:.1f}x a step for 1", pad=22)
    ax.text(
        0,
        1.02,
        "Each step reads all 2.2 GB of weights once, however many sequences share it",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
    )
    save(fig, "batch_size.png")


def main():
    rows = read("mps.csv")
    by_mode(
        rows,
        "tokens_per_s",
        "Throughput",
        "Output tokens per second",
        "throughput.png",
        subtitle="TinyLlama 1.1B on Apple M3 GPU, 16 to 192 output tokens per request",
    )
    by_mode(
        rows, "latency_p95_s", "p95 request latency (log scale)", "Seconds", "latency_p95.png", log=True, fmt="{:.1f} s"
    )
    by_mode(
        rows,
        "ttft_p95_ms",
        "p95 time to first token (log scale)",
        "Milliseconds",
        "ttft_p95.png",
        log=True,
        fmt=lambda ms: f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms",
    )
    kv_cache_chart()
    batch_size_chart()


if __name__ == "__main__":
    main()
