#!/usr/bin/env python3
"""Figure: KFB_0.5(n) under every evaluation metric (analysis/kfb_metrics.py).

rows = FT task, columns = evaluation metric, lines = models; points are the mean over five seeds, bars the
seed SD, and n* = argmax_n KFB_0.5(n) is ringed. A model x task is missing in a panel when G is undefined
(the full-data FT model does not beat the base model under that metric).
A dagger on a metric marks panels whose R rests on a handful of samples (the base model scores < 0.01 on a
retention task, so R swings between 0 and 1); a dagger on a point marks such a model x task.

Input : outputs/kfb_nstar_curve{sfx}.csv, kfb_metrics.csv
Output: outputs/kfb_metrics.pdf (+ .png preview)
Palette / line styles / markers: same as plot_kfb.py and plot_crosstask.py.
usage: python -m analysis.plot_kfb_metrics
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis.plot_kfb import GRID, INK, INK_MUTED, METRIC_LABEL, MODELS, OUT, RATES, TASK, TASKS

ALPHA = "0.5"


def read(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    metrics = list(METRIC_LABEL)
    curve = defaultdict(list)
    for m in metrics:
        for x in read(f"kfb_nstar_curve{'' if m == 'codebleu' else '_' + m}.csv"):
            if x["alpha"] == ALPHA:
                curve[(m, x["model"], x["ft_task"])].append(x)
    reliable = {(x["metric"], x["model"], x["ft_task"]): x["R_reliable"] == "1" for x in read("kfb_metrics.csv")}

    fig, axes = plt.subplots(len(TASKS), len(metrics), figsize=(7.1, 1.3 * len(TASKS) + 0.7), squeeze=False)
    for i, ft in enumerate(TASKS):
        for j, metric in enumerate(metrics):
            ax = axes[i][j]
            for model, _, color, ls, mk in MODELS:
                xs = curve.get((metric, model, ft))
                if not xs:
                    continue
                n = [int(x["rate"]) for x in xs]
                mu = [float(x["KFB_mean"]) for x in xs]
                sd = [float(x["KFB_std"]) for x in xs]
                ax.plot(n, mu, color=color, linestyle=ls, linewidth=1.0, zorder=3)
                ax.errorbar(n, mu, yerr=sd, fmt="none", ecolor=color, elinewidth=0.5, capsize=0, zorder=3)
                ax.plot(n, mu, marker=mk, markersize=3.0, linestyle="none", markerfacecolor=color,
                        markeredgecolor="white", markeredgewidth=0.4, zorder=4, clip_on=False)
                b = [k for k, x in enumerate(xs) if x["is_n_star"] == "1"][0]
                ax.plot([n[b]], [mu[b]], marker="o", markersize=7.0, linestyle="none", markerfacecolor="none",
                        markeredgecolor=color, markeredgewidth=0.9, zorder=5, clip_on=False)
                if not reliable.get((metric, model, ft), True):
                    ax.annotate("$\\dagger$", (n[b], mu[b]), xytext=(3.5, 2.5), textcoords="offset points",
                                fontsize=6, color=INK_MUTED, zorder=6)
            lo, hi = ax.get_ylim()
            if hi - lo < 0.05:   # keep seed noise from looking like a trend; KFB <= 1, so do not reach past 1
                c = min((lo + hi) / 2, 1.003 - 0.025)
                ax.set_ylim(c - 0.025, c + 0.025)
            elif hi > 1.003:
                ax.set_ylim(lo, max(1.003, max(l.get_ydata().max() for l in ax.get_lines() if len(l.get_ydata()))))
            ax.set_xticks([10, 30, 50])
            ax.set_xticks(RATES, minor=True)
            ax.set_xlim(6, 64)
            ax.tick_params(labelsize=5.5, length=2, pad=1.5)
            ax.tick_params(which="minor", length=1.2, width=0.4)
            ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                dag = "$^{\\dagger}$" if any(not v for (m, _, _), v in reliable.items() if m == metric) else ""
                ax.set_title(METRIC_LABEL[metric] + dag, fontsize=7, color=INK, pad=5)
            if j == 0:
                ax.set_ylabel(f"KFB$_{{{ALPHA}}}(n)$\nFT on {TASK[ft].lower()}", fontsize=6.2, color=INK)

    handles = [Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=1.0, markersize=3.0,
                      markeredgecolor="white", markeredgewidth=0.4, label=label)
               for _, label, c, ls, mk in MODELS]
    handles += [Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=7.0,
                       markerfacecolor="none", markeredgewidth=0.9, label="$n^{*}$"),
                Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=3.0,
                       markeredgecolor="white", markeredgewidth=0.4, label="mean $\\pm$ SD over five seeds")]
    fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.7, w_pad=0.3)
    fig.text(0.5, 0.095, "data size $n$ (% of training set)", ha="center", va="center", fontsize=6.5, color=INK)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.2,
               bbox_to_anchor=(0.5, 0.025), handlelength=2.2, columnspacing=1.0, labelcolor=INK)
    fig.text(0.5, 0.0, "$\\dagger$ R rests on a handful of samples: the base model scores < 0.01 on a retention "
             "task under this metric, so R swings between 0 and 1.", ha="center", va="bottom", fontsize=5.6,
             color=INK_MUTED)
    fig.savefig(OUT / "kfb_metrics.pdf", bbox_inches="tight")
    fig.savefig(OUT / "kfb_metrics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "kfb_metrics.pdf")


if __name__ == "__main__":
    main()
