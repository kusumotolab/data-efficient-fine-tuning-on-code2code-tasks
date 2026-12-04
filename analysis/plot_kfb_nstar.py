#!/usr/bin/env python3
"""Figure for n* = argmax_n KFB_alpha(n) (analysis/kfb_nstar.py).

rows = FT task; columns 1-3 = KFB_alpha(n) for alpha = 0.25 / 0.5 / 0.75 (mean +- SD over five seeds),
with n* ringed; column 4 = n* against alpha (0.05..0.95). In column 4 the three models are offset
vertically by -1.5 / 0 / +1.5 points of n so that equal n* values stay visible.

Input : outputs/kfb_nstar{sfx}.csv, kfb_nstar_curve{sfx}.csv
Output: outputs/kfb_nstar{sfx}.pdf (+ .png preview)
        sfx = "" for CodeBLEU, "_{metric}" otherwise
usage: python -m analysis.plot_kfb_nstar [--metric codebleu ...|all]
Palette / line styles / markers: same as plot_kfb.py and plot_crosstask.py.
"""
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis.plot_kfb import GRID, INK, INK_MUTED, METRIC_LABEL, MODELS, OUT, RATES, TASK, TASKS

CURVE_ALPHAS = (0.25, 0.5, 0.75)
OFFSET = {m[0]: off for m, off in zip(MODELS, (-1.5, 0.0, 1.5))}


def read(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def axis_style(ax, top, left, title, ylabel):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", nargs="+", default=["codebleu"], choices=list(METRIC_LABEL) + ["all"])
    args = ap.parse_args()
    metrics = list(METRIC_LABEL) if "all" in args.metric else list(dict.fromkeys(args.metric))
    for metric in metrics:
        plot("" if metric == "codebleu" else f"_{metric}")


def plot(sfx):
    curve = defaultdict(list)
    for x in read(f"kfb_nstar_curve{sfx}.csv"):
        curve[(float(x["alpha"]), x["model"], x["ft_task"])].append(x)
    ns = defaultdict(list)
    for x in read(f"kfb_nstar{sfx}.csv"):
        ns[(x["model"], x["ft_task"])].append((float(x["alpha"]), int(x["n_star"])))

    fts = [t for t in TASKS if any(k[2] == t for k in curve)]
    fig, axes = plt.subplots(len(fts), 4, figsize=(7.1, 1.5 * len(fts) + 0.6), squeeze=False)
    for i, ft in enumerate(fts):
        for j, a in enumerate(CURVE_ALPHAS):
            ax = axes[i][j]
            for model, _, color, ls, mk in MODELS:
                xs = curve.get((a, model, ft))
                if not xs:
                    continue
                n = [int(x["rate"]) for x in xs]
                m = [float(x["KFB_mean"]) for x in xs]
                s = [float(x["KFB_std"]) for x in xs]
                ax.plot(n, m, color=color, linestyle=ls, linewidth=1.2, zorder=3)
                ax.errorbar(n, m, yerr=s, fmt="none", ecolor=color, elinewidth=0.6, capsize=0, zorder=3)
                ax.plot(n, m, marker=mk, markersize=3.8, linestyle="none", markerfacecolor=color,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=4, clip_on=False)
                b = [k for k, x in enumerate(xs) if x["is_n_star"] == "1"][0]
                ax.plot([n[b]], [m[b]], marker="o", markersize=8.5, linestyle="none", markerfacecolor="none",
                        markeredgecolor=color, markeredgewidth=1.0, zorder=5, clip_on=False)
            lo, hi = ax.get_ylim()
            if hi - lo < 0.05:
                c = (lo + hi) / 2
                ax.set_ylim(c - 0.025, c + 0.025)
            ax.set_xticks([10, 30, 50])
            ax.set_xticks(RATES, minor=True)
            ax.set_xlim(6, 64)
            axis_style(ax, i == 0, j == 0, f"KFB$_{{{a:g}}}(n)$", f"FT on\n{TASK[ft].lower()}")
            if i == len(fts) - 1:
                ax.set_xlabel("data size $n$ (% of training set)", fontsize=6.5, color=INK)

        ax = axes[i][3]
        for model, _, color, ls, mk in MODELS:
            v = sorted(ns.get((model, ft), []))
            if not v:
                continue
            al = [a for a, _ in v]
            n = [b + OFFSET[model] for _, b in v]
            ax.plot(al, n, color=color, linestyle=ls, linewidth=1.0, drawstyle="steps-mid", zorder=3)
            ax.plot(al, n, marker=mk, markersize=2.6, linestyle="none", markerfacecolor=color,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=4, clip_on=False)
        ax.axvline(0.5, color=INK_MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        ax.set_yticks(RATES)
        ax.set_ylim(5, 65)
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        ax.set_xlim(0, 1)
        axis_style(ax, i == 0, False, "$n^{*}$ against $\\alpha$", "")
        ax.set_ylabel("$n^{*}$ (%)", fontsize=6.5, color=INK)
        if i == len(fts) - 1:
            ax.set_xlabel("$\\alpha$ (weight on acquisition $G$)", fontsize=6.5, color=INK)

    handles = [Line2D([], [], color=c, linestyle=ls, marker=mk, linewidth=1.2, markersize=3.8,
                      markeredgecolor="white", markeredgewidth=0.5, label=label)
               for _, label, c, ls, mk in MODELS]
    handles += [Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=8.5,
                       markerfacecolor="none", markeredgewidth=1.0, label="$n^{*}$ (argmax of seed mean)"),
                Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=3.8,
                       markeredgecolor="white", markeredgewidth=0.5, label="mean $\\pm$ SD over five seeds")]
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.8, w_pad=0.6)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=1.0, labelcolor=INK)
    fig.savefig(OUT / f"kfb_nstar{sfx}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"kfb_nstar{sfx}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"kfb_nstar{sfx}.pdf")


if __name__ == "__main__":
    main()
