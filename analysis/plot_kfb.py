#!/usr/bin/env python3
"""Figures for the KFB (Knowledge-Forgetting Balance) score (analysis/kfb_analysis.py).

Figure 1  kfb_scores.pdf     rows = FT task, columns = G / R / KFB / BFE, lines = models
Figure 2  kfb_retention.pdf  rows = (FT task -> evaluation task), columns = sample-level retention of
                             the metric (for CodeBLEU also of each CodeBLEU component), positive transfer P,
                             mean BWT
x = sampling rate of the FT task (10..60 %). Points are the mean over five seeds, bars the seed SD.
The 0 % FT model is not drawn: by definition G = KFB = BFE = P = meanBWT = 0 and R = 1 there.
Figure 2 draws a dashed line at R = 1 (no forgetting) and at meanBWT = 0.

Input : outputs/kfb_seed{sfx}.csv
Output: outputs/kfb_scores{sfx}.pdf, kfb_retention{sfx}.pdf (+ .png previews)
        sfx = "_{metric}" for metrics other than CodeBLEU (+ --suffix, e.g. _a0.25)

Palette / line styles / markers: same fixed order as plot_crosstask.py and plot_rq2.py (validated with
the dataviz reference validator, light, --pairs all: worst CVD dE 9.2, normal-vision dE 24.0, all PASS;
#1baf7a has contrast 2.74 -> relieved by line style + marker shape and the legend).
usage: python -m analysis.plot_kfb [--metric codebleu ...|all] [--suffix _a0.25]
"""
import argparse
import csv
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common.config import OUTPUT_DIR as OUT

MODELS = [("codellama-7b-instruct-hf", "CodeLlama-7B", "#2a78d6", "-", "o"),
          ("deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B", "#eb6834", "--", "s"),
          ("qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B", "#1baf7a", "-.", "^")]
RATES = [10, 20, 30, 40, 50, 60]
TASKS = ["CRF", "CTrans", "refactor"]
TASK = {"CRF": "Bug fixing", "CTrans": "Code translation", "refactor": "Refactoring"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2df"
METRIC_LABEL = {"codebleu": "CodeBLEU", "codebertscore": "CodeBERTScore", "crystalbleu": "CrystalBLEU",
                "em": "EM", "syntax": "Syntax validity", "mi": "MI", "css": "CSS"}
MIN_SPAN = 0.05   # smallest y-range of a panel, so that seed noise of ~0.001 does not look like a trend

FIG1_COLS = [("G", "$G$ (acquisition)"), ("R", "$R$ (retention)"), ("KFB", "KFB"),
             ("BFE", "BFE (time-discounted)")]
# (column suffix in kfb_seed.csv, title, reference line); the CodeBLEU components only exist for CodeBLEU
FIG2_COMPONENTS = [("_ngram", "$R$ n-gram", 1.0), ("_weighted_ngram", "$R$ weighted n-gram", 1.0),
                   ("_syntax", "$R$ AST", 1.0), ("_dataflow", "$R$ dataflow", 1.0)]
FIG2_TAIL = [("P", "$P$ (positive transfer)", None), ("meanBWT", "mean BWT", 0.0)]


def fig2_cols(metric):
    return [("", f"$R$ {METRIC_LABEL[metric]}", 1.0)] + (FIG2_COMPONENTS if metric == "codebleu" else []) + FIG2_TAIL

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


def load(sfx):
    """(model, ft, rate) -> list of row dicts (one per seed)."""
    d = defaultdict(list)
    with (OUT / f"kfb_seed{sfx}.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[(row["model"], row["ft_task"], int(row["rate"]))].append(row)
    return d


def series(data, model, ft, col):
    xs, means, sds = [], [], []
    for r in RATES:
        vals = [float(x[col]) for x in data.get((model, ft, r), []) if x.get(col) not in (None, "")]
        if vals:
            xs.append(r)
            means.append(statistics.mean(vals))
            sds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
    return xs, means, sds


def draw(ax, xs, means, sds, color, ls, mk):
    if not xs:
        return
    ax.plot(xs, means, color=color, linestyle=ls, linewidth=1.2, zorder=3)
    ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor=color, elinewidth=0.6, capsize=0, zorder=3)
    ax.plot(xs, means, marker=mk, markersize=3.8, linestyle="none", markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=0.5, zorder=4, clip_on=False)


def style(ax, top, left, title, ylabel):
    lo, hi = ax.get_ylim()
    if hi - lo < MIN_SPAN:
        c = (lo + hi) / 2
        ax.set_ylim(c - MIN_SPAN / 2, c + MIN_SPAN / 2)
    ax.set_xticks([10, 30, 50])
    ax.set_xticks(RATES, minor=True)
    ax.set_xlim(6, 64)
    ax.tick_params(labelsize=6, length=2)
    ax.tick_params(which="minor", length=1.2, width=0.4)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if top:
        ax.set_title(title, fontsize=7.5, color=INK, pad=6)
    if left:
        ax.set_ylabel(ylabel, fontsize=6.5, color=INK)


def legend(fig, y, label_y):
    fig.text(0.5, label_y, "sampling rate of the FT task (%)", ha="center", va="center", fontsize=6.5, color=INK)
    handles = [Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=1.2, markersize=3.8,
                      markeredgecolor="white", markeredgewidth=0.5, label=label)
               for _, label, c, ls, mk in MODELS]
    handles.append(Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=3.8,
                          markeredgecolor="white", markeredgewidth=0.5,
                          label="mean $\\pm$ SD over five seeds"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, y), handlelength=2.4, columnspacing=1.2, labelcolor=INK)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig_scores(data, sfx):
    fts = [t for t in TASKS if any(k[1] == t for k in data)]
    fig, axes = plt.subplots(len(fts), len(FIG1_COLS), figsize=(7.1, 1.45 * len(fts) + 0.5), squeeze=False)
    for i, ft in enumerate(fts):
        for j, (col, title) in enumerate(FIG1_COLS):
            ax = axes[i][j]
            for model, _, color, ls, mk in MODELS:
                draw(ax, *series(data, model, ft, col), color, ls, mk)
            style(ax, i == 0, j == 0, title, f"FT on\n{TASK[ft].lower()}")
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.8, w_pad=0.6)
    legend(fig, 0.0, 0.07)
    save(fig, f"kfb_scores{sfx}")


def fig_retention(data, sfx, metric="codebleu"):
    FIG2_COLS = fig2_cols(metric)
    pairs = []
    for ft in TASKS:
        for ev in TASKS:
            if ev != ft and any(r.get(f"R_{ev}") for k, rows in data.items() if k[1] == ft for r in rows):
                pairs.append((ft, ev))
    width = 7.1 if len(FIG2_COLS) > 4 else 1.05 * len(FIG2_COLS) + 0.6
    fig, axes = plt.subplots(len(pairs), len(FIG2_COLS), figsize=(width, 1.05 * len(pairs) + 0.5), squeeze=False)
    for i, (ft, ev) in enumerate(pairs):
        for j, (key, title, ref) in enumerate(FIG2_COLS):
            col = f"R_{ev}{key}" if key in ("",) or key.startswith("_") else f"{key}_{ev}"
            ax = axes[i][j]
            if ref is not None:
                ax.axhline(ref, color=INK_MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
            for model, _, color, ls, mk in MODELS:
                draw(ax, *series(data, model, ft, col), color, ls, mk)
            style(ax, i == 0, j == 0, title,
                  f"{TASK[ft]}\n$\\rightarrow$ {TASK[ev].lower()}")
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.8, w_pad=0.4)
    legend(fig, 0.0, 0.045)
    save(fig, f"kfb_retention{sfx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", nargs="+", default=["codebleu"], choices=list(METRIC_LABEL) + ["all"])
    ap.add_argument("--suffix", default="", help="suffix of kfb_seed{_metric}{suffix}.csv (e.g. _a0.25, _min)")
    args = ap.parse_args()
    metrics = list(METRIC_LABEL) if "all" in args.metric else list(dict.fromkeys(args.metric))
    for metric in metrics:
        sfx = ("" if metric == "codebleu" else f"_{metric}") + args.suffix
        data = load(sfx)
        fig_scores(data, sfx)
        fig_retention(data, sfx, metric)


if __name__ == "__main__":
    main()
