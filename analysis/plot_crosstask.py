#!/usr/bin/env python3
"""Cross-task figure: scores on the other tasks after fine-tuning on one task (forgetting).

Rows = task pairs (FT task -> evaluation task), columns = metrics, lines = models.
x = sampling rate of the FT task. x = 0 is the 0% FT model (no fine-tuning, hollow
marker). x = 10..60 is the mean corpus-level score over five seeds (filled marker),
with the seed standard deviation as a vertical bar.

Input : results/{eval}_ft-{ft}/{metric dir}/{model}_lora_random_{rate}_seed{seed}.json
        results/{eval}/{metric dir}/{model}_base.json
Output: outputs/crosstask_scores.pdf (+ .png preview)
usage : python -m analysis.plot_crosstask

Palette: same fixed order as plot_tost_vs_full.py (checked for colour-vision deficiency:
worst CVD dE 9.2, normal-vision dE 24.0; the lowest-contrast colour is additionally encoded
by line style and marker shape).
"""
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common.config import OUTPUT_DIR as OUT, RESULTS_DIR as RES

MODELS = [("codellama-7b-instruct-hf", "CodeLlama-7B", "#2a78d6", "-", "o"),
          ("deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B", "#eb6834", "--", "s"),
          ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B", "#1baf7a", "-.", "^")]
RATES = [10, 20, 30, 40, 50, 60]
SEEDS = [0, 7, 42, 123, 314]
METRICS = [("CodeBLEU", "codebleu_score", "codebleu", "codebleu"),
           ("CrystalBLEU", "crystalbleu_score", "crystalbleu", "crystalbleu"),
           ("CodeBERTScore", "codebertscore", "codebertscore", "f1"),
           ("SyntaxValid", "syntax_valid_score", "syntax_valid", "syntax_valid_rate"),
           ("CSS", "code_smell_score", "code_smell_score", "css"),
           ("MI", "mi_score", "mi", "mi")]
TASK = {"CRF": "Bug fixing", "CTrans": "Code translation", "refactor": "Refactoring"}
# (ft, eval). Bug fixing -> refactoring is not drawn: it was evaluated with the per-sample
# refactoring prompt, the 0 % FT model with the fixed one (see README, refactoring prompts).
PAIRS = [("CTrans", "CRF"), ("refactor", "CRF"),
         ("CRF", "CTrans"), ("refactor", "CTrans"),
         ("CTrans", "refactor")]
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2df"


def score(path, block, field):
    with open(path, encoding="utf-8") as f:
        return float(json.load(f)[block][field])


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

fig, axes = plt.subplots(len(PAIRS), len(METRICS), figsize=(7.1, 6.4))
XS = [0] + RATES

for i, (ft, ev) in enumerate(PAIRS):
    for j, (mlabel, mdir, block, field) in enumerate(METRICS):
        ax = axes[i][j]
        for model, _, color, ls, mk in MODELS:
            base = score(RES / ev / mdir / f"{model}_base.json", block, field)
            means, sds = [], []
            for r in RATES:
                xs = [score(RES / f"{ev}_ft-{ft}" / mdir /
                            f"{model}_lora_random_{r}_seed{s}.json", block, field)
                      for s in SEEDS]
                means.append(statistics.mean(xs))
                sds.append(statistics.stdev(xs))
            ys = [base] + means
            ax.plot(XS, ys, color=color, linestyle=ls, linewidth=1.2, zorder=3)
            ax.errorbar(RATES, means, yerr=sds, fmt="none", ecolor=color,
                        elinewidth=0.6, capsize=0, zorder=3)
            ax.plot(RATES, means, marker=mk, markersize=3.8, linestyle="none",
                    markerfacecolor=color, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=4, clip_on=False)
            ax.plot([0], [base], marker=mk, markersize=3.8, linestyle="none",
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.0, zorder=4, clip_on=False)

        ax.set_xticks([0, 20, 40, 60])
        ax.set_xticks(RATES, minor=True)
        ax.set_xlim(-4, 64)
        ax.tick_params(labelsize=6, length=2)
        ax.tick_params(which="minor", length=1.2, width=0.4)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if i == 0:
            ax.set_title(mlabel, fontsize=7.5, color=INK, pad=6)
        if j == 0:
            ax.set_ylabel(f"{TASK[ft]}\n$\\rightarrow$ {TASK[ev].lower()}",
                          fontsize=6.5, color=INK)
        if i == len(PAIRS) - 1:
            ax.set_xlabel("sampling rate (%)", fontsize=6.5, color=INK)

handles = [Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=1.2,
                  markersize=3.8, markeredgecolor="white", markeredgewidth=0.5,
                  label=label)
           for _, label, c, ls, mk in MODELS]
handles += [
    Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=3.8,
           markerfacecolor="white", markeredgewidth=1.0, label="0% FT model"),
    Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=3.8,
           markeredgecolor="white", markeredgewidth=0.5,
           label="$m$% FT model (mean $\\pm$ SD over five seeds)"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=6.5, bbox_to_anchor=(0.5, -0.005), handlelength=2.4,
           columnspacing=1.2, labelcolor=INK)

fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.8, w_pad=0.4)
fig.savefig(OUT / "crosstask_scores.pdf", bbox_inches="tight")
fig.savefig(OUT / "crosstask_scores.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "crosstask_scores.pdf")
