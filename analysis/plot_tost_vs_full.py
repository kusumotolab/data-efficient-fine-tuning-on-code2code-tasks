#!/usr/bin/env python3
"""Figure: difference between random r % FT and full-data FT (random 100 %) and TOST equivalence.

rows = tasks, columns = metrics, lines = models. The y axis is the difference from the
full-data FT model in % of its mean score. The equivalence margin is delta = 0.05 x that mean,
so the equivalence region is the +-5 % band. Filled markers are equivalent by TOST
(Holm-adjusted p < 0.05), hollow markers are not.

Input : outputs/tost_5seed.csv (analysis.tost_vs_full)
Output: outputs/rq2_tost_equivalence.pdf (+ .png preview)
usage: python -m analysis.plot_tost_vs_full
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from common.config import OUTPUT_DIR as OUT

TASKS = [("refinement", "Code refinement"),
         ("translation", "Code translation"),
         ("refactoring", "Refactoring")]
METRICS = [("codebleu", "CodeBLEU"),
           ("crystalbleu", "CrystalBLEU"),
           ("codebertscore", "CodeBERTScore"),
           ("syntax", "Syntactic validity"),
           ("mi", "Maintainability Index"),
           ("css", "Code Smell Score")]
# fixed colour order + double encoding (line style, marker)
MODELS = [("codellama-7b-instruct-hf", "CodeLlama-7B", "#2a78d6", "-", "o"),
          ("deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B", "#eb6834", "--", "s"),
          ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B", "#1baf7a", "-.", "^")]
RATES = [10, 20, 30, 40, 50, 60]
MARGIN_PCT = 5.0  # equivalence margin (% of the full-data FT mean)
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2df"
BAND = "#efeeeb"
REF = "#8a8984"

# ---------------------------------------------------------------- data
# (task, metric, model) -> {rate: (difference from full-data FT in %, equivalent?)}
D = defaultdict(dict)
with (OUT / "tost_5seed.csv").open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rel = float(r["mean_diff"]) / float(r["delta"]) * MARGIN_PCT
        D[(r["task"], r["metric"], r["model"])][int(r["rate"])] = (rel, r["equiv"] == "True")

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

fig, axes = plt.subplots(len(TASKS), len(METRICS), figsize=(7.1, 4.4))

for i, (task, task_label) in enumerate(TASKS):
    for j, (metric, metric_label) in enumerate(METRICS):
        ax = axes[i][j]
        # equivalence region (+-delta) and the zero line
        ax.axhspan(-MARGIN_PCT, MARGIN_PCT, color=BAND, linewidth=0, zorder=0)
        ax.axhline(0, color=REF, linewidth=0.6, zorder=1)

        vals = [-MARGIN_PCT, MARGIN_PCT]
        for model, _, color, ls, mk in MODELS:
            cell = D.get((task, metric, model), {})
            xs = [r for r in RATES if r in cell]
            ys = [cell[r][0] for r in xs]
            vals += ys
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=1.2, zorder=3)
            for x, y in zip(xs, ys):
                equiv = cell[x][1]
                ax.plot([x], [y], marker=mk, markersize=4.2, linestyle="none",
                        markerfacecolor=color if equiv else "white",
                        markeredgecolor="white" if equiv else color,
                        markeredgewidth=0.5 if equiv else 1.0, zorder=4, clip_on=False)

        # the y axis always contains the equivalence region (+-5 %), so that tiny differences
        # are not stretched to look large
        lo, hi = min(vals), max(vals)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)

        ax.set_xticks(RATES)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(labelsize=6.5, length=2)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if i == 0:
            ax.set_title(metric_label, fontsize=7.5, color=INK, pad=6)
        if j == 0:
            ax.set_ylabel(f"{task_label}\ndiff. from full (%)", fontsize=7, color=INK)
        if i == len(TASKS) - 1:
            ax.set_xlabel("sampling rate (%)", fontsize=7, color=INK)

handles = [Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=1.2,
                  markersize=4.2, markeredgecolor="white", markeredgewidth=0.5,
                  label=label)
           for _, label, c, ls, mk in MODELS]
handles += [
    Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=4.2,
           markeredgecolor="white", markeredgewidth=0.5,
           label="equivalent (TOST, Holm $p$ < 0.05)"),
    Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=4.2,
           markerfacecolor="white", markeredgewidth=1.0, label="not equivalent"),
    Patch(facecolor=BAND, edgecolor="none", label="±5% margin"),
]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
           fontsize=6.5, bbox_to_anchor=(0.5, -0.005), handlelength=2.4,
           columnspacing=1.2, labelcolor=INK)

fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8, w_pad=0.4)
fig.savefig(OUT / "rq2_tost_equivalence.pdf", bbox_inches="tight")
fig.savefig(OUT / "rq2_tost_equivalence.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "rq2_tost_equivalence.pdf")
