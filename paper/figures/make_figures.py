"""Build the paper's figures from the measured numbers. No figure is drawn by hand.

Every value here is copied from RESULTS.md or recomputed from the prediction files in
paper/data/. Run from the paper/ directory:

    python figures/make_figures.py

Writes PDF (for LaTeX) and PNG (for reading) into figures/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DATA = HERE.parent / "data"

# Print-friendly, colour-blind-safe palette. Grey for the untrained model, warm for the
# clinical-only adapter, dark blue for the final one, pale blues for the taggers.
BASE = "#9aa0a6"
CLIN = "#c98a3f"
MIX = "#2f4b7c"
TAG = "#a6bddb"
TAG2 = "#6699cc"
INK = "#1b1b1b"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.edgecolor": "#4d4d4d",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- figure 1
# Leak rate against retention. The clinical-only adapter sits high on both axes on general
# prose: it kept the passage and kept the identifiers, which is the signature of a copy.
def fig_leak_retention():
    systems = [
        ("Base, prompted", BASE, 75.51, 78.7, 81.00, 81.8),
        ("Clinical-only adapter", CLIN, 0.24, 85.7, 86.08, 97.8),
        ("Mixed adapter", MIX, 0.11, 85.7, 1.12, 91.2),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)

    # Hand-placed label offsets: on the clinical panel the two adapters sit at the same
    # retention and would otherwise print on top of each other.
    offsets = {
        "Clinical held-out": {"Base, prompted": (8, -3),
                              "Clinical-only adapter": (8, 4),
                              "Mixed adapter": (-12, -13)},
        "General prose, 300 rows": {"Base, prompted": (-16, -13),
                                    "Clinical-only adapter": (-96, -3),
                                    "Mixed adapter": (9, -3)},
    }
    for ax, (title, ci, pi) in zip(
            axes, [("Clinical held-out", 2, 3), ("General prose, 300 rows", 4, 5)]):
        for i, (name, colour, *vals) in enumerate(systems):
            leak, ret = vals[ci - 2], vals[pi - 2]
            ax.scatter(max(leak, 0.08), ret, s=70, color=colour, zorder=3,
                       edgecolor="white", linewidth=0.8)
            ax.annotate(name, (max(leak, 0.08), ret), textcoords="offset points",
                        xytext=offsets[title][name], fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.06, 200)
        ax.set_xlabel("identifier leak rate, % (log scale; lower is better)")
        ax.set_title(title, fontsize=9, pad=6)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("content retained, %")
    axes[0].set_ylim(74, 101)
    save(fig, "fig1_leak_retention")


# ---------------------------------------------------------------- figure 2
# The quantisation ladder. Two panels because leak and fidelity are different units; a
# twin axis would let the reader infer a relationship that is not there.
def fig_quantisation():
    builds = ["PyTorch\nfp16", "GGUF\nQ8_0", "GGUF\nQ4_K_M"]
    clin_leak = [0.113, 0.10, 0.17]
    prose_leak = [1.12, 1.46, 1.57]
    clin_f1 = [0.9237, 0.9223, 0.9222]
    prose_f1 = [0.9505, 0.9506, 0.9489]

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(builds))
    w = 0.36

    a.bar(x - w / 2, clin_leak, w, color=MIX, label="clinical")
    a.bar(x + w / 2, prose_leak, w, color=TAG2, label="general prose")
    a.set_yscale("log")
    a.set_ylim(0.06, 4)
    a.set_xticks(x, builds)
    a.set_ylabel("leak rate, % (log scale)")
    a.set_title("Identifier leakage", fontsize=9, pad=6)
    a.legend(frameon=False, fontsize=7.5, loc="upper left")
    for xi, v in zip(x - w / 2, clin_leak):
        a.text(xi, v * 1.15, f"{v:.2f}", ha="center", fontsize=6.5)
    for xi, v in zip(x + w / 2, prose_leak):
        a.text(xi, v * 1.15, f"{v:.2f}", ha="center", fontsize=6.5)

    b.bar(x - w / 2, clin_f1, w, color=MIX, label="clinical")
    b.bar(x + w / 2, prose_f1, w, color=TAG2, label="general prose")
    b.set_ylim(0.90, 0.96)
    b.set_xticks(x, builds)
    b.set_ylabel("token F1 vs gold rewrite")
    b.set_title("Fidelity", fontsize=9, pad=6)
    b.legend(frameon=False, fontsize=7.5, loc="upper left")
    for xi, v in zip(x - w / 2, clin_f1):
        b.text(xi, v + 0.0015, f"{v:.3f}", ha="center", fontsize=6.5)
    for xi, v in zip(x + w / 2, prose_f1):
        b.text(xi, v + 0.0015, f"{v:.3f}", ha="center", fontsize=6.5)

    for ax in (a, b):
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    save(fig, "fig2_quantisation")


# ---------------------------------------------------------------- figure 3
# Per-label leakage on general prose, mixed adapter. The denominator is printed on each bar
# because eight leaks over eighteen labels is not a per-label measurement.
def fig_per_label():
    d = json.load(open(DATA / "eval_prose300_leak_mixed_s0.json"))
    rows = sorted(d["by_label"].items(), key=lambda kv: (kv[1]["rate"], kv[1]["total"]))
    labels = [k.replace("_", " ") for k, _ in rows]
    rates = [v["rate"] * 100 for _, v in rows]
    # use the recorded counts, not a reconstruction from the rounded rate
    counts = [f'{v["leaked"]}/{v["total"]}' for _, v in rows]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(labels))
    bars = ax.barh(y, rates, color=MIX, height=0.66)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlabel("leak rate, % (of planted spans in that class)")
    ax.set_xlim(0, 9)
    for yi, (bar, c) in enumerate(zip(bars, counts)):
        ax.text(bar.get_width() + 0.12, yi, c, va="center", fontsize=6.5, color="#555555")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    save(fig, "fig3_per_label")


# ---------------------------------------------------------------- figure 4
# The label-tag probe: five passages, 45 planted identifiers, rewritten twice.
def fig_label_tag():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    conds = ["with label tag", "without label tag"]
    vals = [0.0, 75.6]
    counts = ["0 / 15", "34 / 45"]
    bars = ax.bar(conds, vals, color=[MIX, CLIN], width=0.55)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, c,
                ha="center", fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("identifiers surviving, %")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    save(fig, "fig4_label_tag")


# ---------------------------------------------------------------- figure 5
# Composition of the final training mix: clinical pairs plus the repeated general-prose rows.
def fig_data_mix():
    fig, ax = plt.subplots(figsize=(6.4, 1.9))

    labels = ["clinical pairs", "general-prose pairs\n(700 x 5)"]
    vals = [22642, 3500]
    bars = ax.barh(labels, vals, color=[MIX, TAG2], height=0.5)
    ax.set_xlabel("training rows in the final mix (26,142 total)")
    ax.set_title("Composition of the gradient", fontsize=9, pad=6)
    ax.set_xlim(0, 26000)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + 400, bar.get_y() + bar.get_height() / 2, f"{v:,}",
                va="center", fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    save(fig, "fig5_data_mix")


if __name__ == "__main__":
    fig_leak_retention()
    fig_quantisation()
    fig_per_label()
    fig_label_tag()
    fig_data_mix()
