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


def fig_post_results():
    models = ["Qwen3-0.6B\nprompted", "Clinical-only\nadapter", "Anamika-0.6B"]
    leak = {"Clinical": (75.51, 0.24, 0.11), "Prose": (81.00, 86.08, 1.12)}
    clean = {"Clinical": (17.46, 99.47, 99.68), "Prose": (1.89, 1.78, 96.67)}

    fig, (ax_leak, ax_clean) = plt.subplots(2, 1, figsize=(6.4, 4.8))
    x = np.arange(len(models))
    w = 0.36
    for shift, name, color in ((-w / 2, "Clinical", MIX), (w / 2, "Prose", CLIN)):
        rects = ax_leak.bar(x + shift, leak[name], width=w, label=name, color=color)
        for rect in rects:
            ax_leak.annotate(
                f"{rect.get_height():.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.5, color=INK,
            )
        rects = ax_clean.bar(x + shift, clean[name], width=w, label=name, color=color)
        for rect in rects:
            ax_clean.annotate(
                f"{rect.get_height():.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=6.5, color=INK,
            )
    ax_leak.set_title("Leak rate (% of planted spans; lower is better)", fontsize=9, pad=6)
    ax_clean.set_title("Rows fully clean (% of rows; higher is better)", fontsize=9, pad=6)
    ax_clean.set_xticks(x, models)
    ax_leak.set_xticks(x, [""] * len(models))
    ax_leak.set_ylim(0, 108)
    ax_clean.set_ylim(0, 118)
    ax_leak.legend(frameon=False, ncol=2, fontsize=7.5, loc="upper right")
    for ax in (ax_leak, ax_clean):
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
    save(fig, "fig6_results")


def fig_post_taggers():
    systems = {
        "Presidio": {"Clinical": (93.83, 31.87), "Prose": (96.07, 34.04)},
        "GLiNER-small": {"Clinical": (90.51, 20.37), "Prose": (94.80, 23.85)},
        "Anamika-0.6B": {"Clinical": (85.70, 0.11), "Prose": (91.20, 1.12)},
    }
    markers = {"Presidio": "s", "GLiNER-small": "D", "Anamika-0.6B": "o"}
    split_color = {"Clinical": MIX, "Prose": CLIN}

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, info in systems.items():
        for split in ("Clinical", "Prose"):
            ret, leak = info[split]
            ax.scatter(ret, leak, s=80, color=split_color[split], marker=markers[name],
                       edgecolor="white", linewidth=0.9, zorder=3)
            ax.annotate(f"{leak:.2f}", (ret, leak), xytext=(0, 9),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.5, color=INK)

    ax.set_xlim(82, 101)
    ax.set_ylim(0, 40)
    ax.set_xticks([85, 90, 95, 100])
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Retention (% of original passage kept)")
    ax.set_ylabel("Leak rate (% of planted spans surviving)")
    ax.set_title("Span taggers vs. rewriting: retention--leak trade-off", fontsize=9, pad=6)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color="none",
                   markerfacecolor=split_color["Clinical"], markeredgecolor="white",
                   markersize=8, label="Clinical"),
        plt.Line2D([], [], marker="o", linestyle="", color="none",
                   markerfacecolor=split_color["Prose"], markeredgecolor="white",
                   markersize=8, label="Prose"),
        plt.Line2D([], [], marker="s", linestyle="", color="none",
                   markerfacecolor="#9aa0a6", markeredgecolor="white",
                   markersize=8, label="Presidio"),
        plt.Line2D([], [], marker="D", linestyle="", color="none",
                   markerfacecolor="#9aa0a6", markeredgecolor="white",
                   markersize=8, label="GLiNER-small"),
        plt.Line2D([], [], marker="o", linestyle="", color="none",
                   markerfacecolor="#9aa0a6", markeredgecolor="white",
                   markersize=8, label="Anamika-0.6B"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left", ncol=1, fontsize=7.5)
    save(fig, "fig7_taggers")


def fig_post_quant():
    splits = ("Clinical", "Prose")
    panels = [
        {"title": "Leak rate (%); lower is better",
         "values": {"Clinical": (0.10, 0.17), "Prose": (1.46, 1.57)},
         "fmt": "{:.2f}", "pad": 0.55},
        {"title": "Rows fully clean (%)",
         "values": {"Clinical": (99.7, 99.6), "Prose": (95.7, 95.7)},
         "fmt": "{:.1f}", "pad": 1.4},
        {"title": "Token F1 vs gold rewrite",
         "values": {"Clinical": (0.9223, 0.9222), "Prose": (0.9506, 0.9489)},
         "fmt": "{:.4f}", "pad": 0.006},
        {"title": "Text retention (%)",
         "values": {"Clinical": (85.54, 85.54), "Prose": (91.31, 91.04)},
         "fmt": "{:.2f}", "pad": 1.4},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.8))
    axes = axes.ravel()
    x = np.arange(len(splits))
    off = 0.10

    for ax, panel in zip(axes, panels):
        for i, split in enumerate(splits):
            y8, y4 = panel["values"][split]
            ax.plot([i - off, i + off], [y8, y4], color="#bcd3c0", lw=1.4,
                    zorder=1, solid_capstyle="round")
            ax.scatter(i - off, y8, s=50, color=MIX, edgecolor="white",
                       linewidth=0.8, zorder=3, label="Q8_0, 639 MB" if i == 0 else None)
            ax.scatter(i + off, y4, s=50, color=TAG2, edgecolor="white",
                       linewidth=0.8, zorder=3, label="Q4_K_M, 397 MB" if i == 0 else None)
            ax.annotate(panel["fmt"].format(y8), (i - off, y8), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.5, color="#555555")
            ax.annotate(panel["fmt"].format(y4), (i + off, y4), xytext=(0, -7),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=6.5, color=INK)

        vals = [v for pair in panel["values"].values() for v in pair]
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - panel["pad"], hi + panel["pad"])
        ax.set_xlim(-0.55, len(splits) - 0.45)
        ax.set_title(panel["title"], fontsize=8.5, pad=5)
        ax.set_xticks(x, splits, fontsize=8)
        ax.tick_params(axis="both", length=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)

    axes[0].legend(frameon=False, loc="upper center", ncol=2, fontsize=7)
    save(fig, "fig8_quant")


if __name__ == "__main__":
    fig_leak_retention()
    fig_quantisation()
    fig_per_label()
    fig_label_tag()
    fig_data_mix()
    fig_post_results()
    fig_post_taggers()
    fig_post_quant()
