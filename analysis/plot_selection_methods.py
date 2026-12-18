#!/usr/bin/env python3
"""Figure: CodeBLEU per selection method and sampling rate (3 tasks x 3 models, small multiples).

Input : outputs/sample_mean_scores.csv (analysis.scores_and_friedman)
Output: outputs/rq1_selection_methods.pdf (+ .png preview)

The palette was checked for colour-vision deficiency (worst all-pairs CVD dE 9.2, normal-vision
dE 16.3); the lowest-contrast colour is additionally encoded by line style and marker shape.
usage: python -m analysis.plot_selection_methods
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common.config import OUTPUT_DIR as OUT

TASKS = [("refinement", "Code refinement"),
         ("translation", "Code translation"),
         ("refactoring", "Refactoring")]
MODELS = [("codellama-7b-instruct-hf", "CodeLlama-7B"),
          ("deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B"),
          ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B")]
RATES = [10, 20, 30, 40, 50, 60]

# fixed colour order + double encoding (line style, marker), in the order the methods are introduced
SERIES = [
    ("random",      "random",      "#2a78d6", "-",   "o"),
    ("complexity",  "complexity",  "#eb6834", "--",  "s"),
    ("consistency", "consistency", "#1baf7a", "-.",  "^"),
    ("dual",        "dual",        "#4a3aa7", ":",   "D"),
]
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2df"
EQUIV_SCALE = 0.05  # smallest difference regarded as practically relevant (equivalence margin)
REF = "#8a8984"

# ---------------------------------------------------------------- data
S = defaultdict(dict)
with (OUT / "sample_mean_scores.csv").open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["metric"] != "codebleu":
            continue
        S[(r["task"], r["model"])][(r["method"], int(r["rate"]))] = (
            float(r["mean"]), float(r["std"]))

# ---------------------------------------------------------------- figure
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.linewidth": 0.5,
    "axes.edgecolor": INK_MUTED,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "pdf.fonttype": 42,
})

fig, axes = plt.subplots(3, 3, figsize=(7.1, 5.6))

for i, (task, task_label) in enumerate(TASKS):
    for j, (model, model_label) in enumerate(MODELS):
        ax = axes[i][j]
        cell = S[(task, model)]

        # reference line at the full-data FT (100 %) score
        full = cell.get(("random", 100))
        if full:
            ax.axhline(full[0], color=REF, linewidth=0.7, zorder=1)

        for key, label, color, ls, mk in SERIES:
            xs = [r for r in RATES if (key, r) in cell]
            ys = [cell[(key, r)][0] for r in xs]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.6,
                    marker=mk, markersize=4.0, markeredgecolor="white",
                    markeredgewidth=0.6, zorder=3, clip_on=False)
            # random / consistency have five seeds: show the spread as a band
            sds = [cell[(key, r)][1] for r in xs]
            if any(s > 0 for s in sds):
                ax.fill_between(xs,
                                [y - s for y, s in zip(ys, sds)],
                                [y + s for y, s in zip(ys, sds)],
                                color=color, alpha=0.13, linewidth=0, zorder=2)

        # minimum y-range: stretching the axis of a panel with tiny variation would make
        # differences that are practically zero look large.
        vals = [v for (m, r), (v, _) in cell.items() if r in RATES]
        if full:
            vals.append(full[0])
        lo, hi = min(vals), max(vals)
        # The minimum is 0.05: below this, differences in automatic metrics do not reliably
        # reflect differences in human-judged quality (same scale as the equivalence margin).
        floor_span = EQUIV_SCALE
        if hi - lo < floor_span:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - floor_span / 2, mid + floor_span / 2
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)

        ax.set_xticks(RATES)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if i == 0:
            ax.set_title(model_label, fontsize=8, color=INK, pad=8)
        if j == 0:
            ax.set_ylabel(f"{task_label}\nCodeBLEU", fontsize=7.5, color=INK)
        if i == 2:
            ax.set_xlabel("sampling rate (\\%)" if False else "sampling rate (%)",
                          fontsize=7.5, color=INK)
        if full:
            ax.annotate(f"100%: {full[0]:.3f}",
                        xy=(60, full[0]), xytext=(0, 3), textcoords="offset points",
                        ha="right", va="bottom", fontsize=6, color=INK_MUTED)

handles = [Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=1.6,
                  markersize=4.0, markeredgecolor="white", markeredgewidth=0.6,
                  label=label)
           for _, label, c, ls, mk in SERIES]
handles.append(Line2D([], [], color=REF, linewidth=0.7,
                      label="full-data FT (100 %)"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, -0.005), handlelength=2.6,
           columnspacing=1.6, labelcolor=INK)

fig.tight_layout(rect=(0, 0.045, 1, 1))
fig.savefig(OUT / "rq1_selection_methods.pdf", bbox_inches="tight")
fig.savefig(OUT / "rq1_selection_methods.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "rq1_selection_methods.pdf")
