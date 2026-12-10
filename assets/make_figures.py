"""Regenerate the README figures.

    python assets/make_figures.py

Writes assets/permissions.png (who can read whom) and assets/benchmark.png
(H100 speed and memory, from benchmarks/results/h100.jsonl).
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"

OURS, BLACK, DGRAY, LGRAY, REF, BG = "#D9402B", "#000000", "#555555", "#BDBDBD", "#A0A0A0", "#F7F7F7"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.facecolor": BG,
        "axes.edgecolor": "black",
        "axes.linewidth": 1.3,
        "axes.grid": True,
        "grid.color": "white",
        "grid.linewidth": 1.0,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 2.0,
        "legend.frameon": True,
        "legend.fancybox": True,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "#CCCCCC",
        "hatch.linewidth": 0.8,
        "errorbar.capsize": 3,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


# ---------------------------------------------------------------------------
# Figure 1: permission matrices
# ---------------------------------------------------------------------------

ALLOWED, ROLE, OTHER = 2, 1, 0  # allowed, blocked by role (context -> target), blocked by group or time


def permissions(is_context, group=None, time=None):
    n = len(is_context)
    group = group or [0] * n
    out = np.full((n, n), OTHER)
    for i in range(n):
        for j in range(n):
            if group[i] != group[j] or (time and time[j] > time[i]):
                continue
            out[i, j] = ROLE if is_context[i] and not is_context[j] else ALLOWED
    return out


def draw_matrix(ax, m, labels, title):
    n = len(labels)
    ax.imshow(m == ALLOWED, cmap=ListedColormap([BG, OURS]), vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(m == ROLE), strict=True):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=LGRAY, hatch="////", edgecolor=DGRAY, lw=0))
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    ax.text(0.5, -0.04, title, transform=ax.transAxes, ha="center", va="top", fontsize=10)


def figure_permissions():
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [5, 6, 10]})

    # Left: one group, two targets and three context tokens.
    ctx = [False, False, True, True, True]
    draw_matrix(
        axes[0], permissions(ctx), [r"$t_1$", r"$t_2$", r"$c_1$", r"$c_2$", r"$c_3$"], r"$\bf{Left}$: one group"
    )

    # Middle: two groups packed in one row, interleaved.
    ctx = [False, False, True, False, True, True]
    grp = [0, 1, 0, 1, 0, 1]
    draw_matrix(
        axes[1],
        permissions(ctx, grp),
        [r"$t^A$", r"$t^B$", r"$c^A$", r"$t^B$", r"$c^A$", r"$c^B$"],
        r"$\bf{Middle}$: packed groups",
    )

    # Right: pooled AR, two chunk summaries + eight causal tokens with a clock.
    ctx = [True, True] + [False] * 8
    t = [4, 8, 1, 2, 3, 4, 5, 6, 7, 8]
    draw_matrix(
        axes[2],
        permissions(ctx, time=t),
        [r"$s_{1:4}$", r"$s_{5:8}$"] + [rf"$h_{k}$" for k in range(1, 9)],
        r"$\bf{Right}$: summaries with a clock",
    )
    axes[2].tick_params(axis="x", labelrotation=90)

    axes[0].set_ylabel("query")
    for ax in axes:
        ax.set_xlabel("key", labelpad=2)
        ax.xaxis.set_label_position("top")

    handles = [
        Patch(facecolor=OURS, edgecolor="black", lw=0.6, label="may read"),
        Patch(facecolor=LGRAY, edgecolor=DGRAY, hatch="////", lw=0.6, label="context never reads targets"),
        Patch(facecolor=BG, edgecolor="black", lw=0.6, label="other group, or not yet available"),
    ]
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
    fig.savefig(OUT / "permissions.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: H100 benchmark
# ---------------------------------------------------------------------------

WORKLOADS = [  # (workload id, label), bf16, dim_head = 64
    ("variables_n4", "16k samples × 4 variables"),
    ("variables_n16", "16k samples × 16 variables"),
    ("variables_n32", "16k samples × 32 variables"),
    ("packed_16-128_contiguous", "packed groups of 16–128"),
    ("packed_256-2048_contiguous", "packed groups of 256–2048"),
    ("pooled_ar_T8192", "pooled AR, 8k tokens"),
    ("prefix_lm_ctx0.5", "prefix LM, 2k tokens"),
]


def load_bench():
    rows = [json.loads(l) for l in open(ROOT / "benchmarks/results/h100.jsonl") if l.strip()]
    by = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r["dtype"] == "bf16" and r["dim_head"] == 64:
            by[(r["workload"], r["mode"], r["backend"])].append(r)
    return by


def speedups(by, mode):
    mid, lo, hi = [], [], []
    for w, _ in WORKLOADS:
        t = [r["median_ms"] for r in by[(w, mode, "torch")]]
        k = [r["median_ms"] for r in by[(w, mode, "triton")]]
        mid.append(np.median(t) / np.median(k))
        lo.append(min(t) / max(k))  # conservative, as in the README tables
        hi.append(max(t) / min(k))
    return np.array(mid), np.array(lo), np.array(hi)


def draw_speedup(ax, by, mode, title):
    s, lo, hi = speedups(by, mode)
    y = np.arange(len(WORKLOADS))
    ax.barh(y, s - 1, left=1, height=0.62, color=OURS, edgecolor="black", lw=0.6)
    ax.errorbar(s, y, xerr=[s - lo, hi - s], fmt="none", ecolor=BLACK, elinewidth=0.9, capsize=2)
    ax.axvline(1, color=REF, ls=":", lw=2)
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.5, 16)
    ax.set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5×", "1×", "2×", "4×", "8×", "16×"])
    ax.minorticks_off()
    for yi, v, h in zip(y, s, hi, strict=True):
        ax.text(max(v, h, 1) * 1.08, yi, f"{v:.1f}×", va="center", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("speedup over PyTorch (→ better)")


def figure_benchmark():
    by = load_bench()
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    draw_speedup(axes[0], by, "fwd", r"$\bf{Left}$: inference")
    draw_speedup(axes[1], by, "fwd_bwd", r"$\bf{Middle}$: training")

    ax = axes[2]
    y = np.arange(len(WORKLOADS))
    mem = {b: [max(r["peak_mem_mb"] for r in by[(w, "fwd_bwd", b)]) for w, _ in WORKLOADS] for b in ("torch", "triton")}
    ax.barh(
        y - 0.19,
        mem["torch"],
        height=0.36,
        color=LGRAY,
        hatch="xx",
        edgecolor="black",
        lw=0.6,
        label="PyTorch, masked SDPA",
    )
    ax.barh(y + 0.19, mem["triton"], height=0.36, color=OURS, edgecolor="black", lw=0.6, label=r"$\bf{Triton\ kernel}$")
    ax.set_xscale("log")
    ax.set_xlim(50, 8000)
    ax.set_xlabel("peak training MB (← better)")
    ax.set_title(r"$\bf{Right}$: training memory", fontsize=10)

    axes[0].set_yticks(y, [label for _, label in WORKLOADS])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.08, 1, 1))
    handles = [
        Patch(facecolor=OURS, edgecolor="black", lw=0.6, label=r"$\bf{Triton\ kernel}$"),
        Patch(facecolor=LGRAY, edgecolor="black", hatch="xx", lw=0.6, label="PyTorch, masked SDPA"),
        plt.Line2D([], [], color=REF, ls=":", lw=2, label="PyTorch speed (1×)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
    fig.savefig(OUT / "benchmark.png")
    plt.close(fig)


if __name__ == "__main__":
    figure_permissions()
    figure_benchmark()
    print("wrote", OUT / "permissions.png", OUT / "benchmark.png")
