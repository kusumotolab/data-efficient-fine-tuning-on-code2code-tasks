#!/usr/bin/env python3
"""Figure: acquisition G against retention R and the Pareto front over data sizes (analysis/kfb_pareto.py).

One figure per evaluation metric. rows = FT task, columns = model; x = retention R (= 1 - forgetting F),
y = acquisition G_raw (not clipped at 1). One point per data size n = 10..60 % (mean over five seeds),
labelled with n. Filled markers are Pareto-optimal in (G_raw, R) and joined by a line; hollow markers are
dominated; the ringed point is the compromise (Pareto point closest to the ideal (G, R) = (1, 1)), the
diamond the KFB_0.5 n*. A panel says why it is empty when G is undefined, and carries a dagger when R rests on
a handful of samples (base score < 0.01 on a retention task).

Input : outputs/kfb_pareto.csv
Output: outputs/kfb_pareto{sfx}.pdf (+ .png preview); sfx = "" for CodeBLEU, "_{metric}" otherwise
Palette / line styles / markers: same as plot_kfb.py and plot_crosstask.py.
usage: python -m analysis.plot_kfb_pareto [--metric codebleu ...|all]
"""
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from analysis.plot_kfb import GRID, INK, INK_MUTED, METRIC_LABEL, MODELS, OUT, TASK, TASKS


def read():
    pts = defaultdict(list)
    with (OUT / "kfb_pareto.csv").open(encoding="utf-8") as f:
        for x in csv.DictReader(f):
            pts[(x["metric"], x["model"], x["ft_task"])].append(x)
    return pts


def plot(pts, metric):
    fig, axes = plt.subplots(len(TASKS), len(MODELS), figsize=(5.6, 1.65 * len(TASKS) + 0.7), squeeze=False)
    for i, ft in enumerate(TASKS):
        for j, (model, label, color, ls, mk) in enumerate(MODELS):
            ax = axes[i][j]
            xs = pts.get((metric, model, ft))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=5.5, length=2, pad=1.5)
            if i == 0:
                ax.set_title(label, fontsize=7, color=INK, pad=5)
            if j == 0:
                ax.set_ylabel(f"FT on {TASK[ft].lower()}\nacquisition $G$", fontsize=6.2, color=INK)
            if not xs:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.5, 0.5, "$G$ undefined:\nfull-data FT does not\nbeat the base model", ha="center",
                        va="center", fontsize=5.8, color=INK_MUTED, transform=ax.transAxes)
                continue
            g = [float(x["G_raw"]) for x in xs]
            r = [float(x["R"]) for x in xs]
            par = sorted((k for k, x in enumerate(xs) if x["pareto"] == "1"), key=lambda k: (r[k], -g[k]))
            dom = [k for k, x in enumerate(xs) if x["pareto"] != "1"]
            ax.plot([r[k] for k in par], [g[k] for k in par], color=color, linestyle=ls, linewidth=1.0, zorder=3)
            ax.plot([r[k] for k in dom], [g[k] for k in dom], marker=mk, markersize=3.6, linestyle="none",
                    markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.7, zorder=4, clip_on=False)
            ax.plot([r[k] for k in par], [g[k] for k in par], marker=mk, markersize=4.2, linestyle="none",
                    markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.5, zorder=5, clip_on=False)
            for k, x in enumerate(xs):
                if x["compromise"] == "1":
                    ax.plot([r[k]], [g[k]], marker="o", markersize=8.5, linestyle="none", markerfacecolor="none",
                            markeredgecolor=INK, markeredgewidth=0.7, zorder=6, clip_on=False)
                if x["kfb_nstar"] == "1":
                    ax.plot([r[k]], [g[k]], marker="D", markersize=11.0, linestyle="none", markerfacecolor="none",
                            markeredgecolor=INK_MUTED, markeredgewidth=0.6, zorder=6, clip_on=False)
            # labels: offset points that sit on top of each other
            seen = defaultdict(int)
            for k, x in enumerate(xs):
                key = (round(r[k], 4), round(g[k], 4))
                ax.annotate(x["rate"], (r[k], g[k]), xytext=(4, 2 - 6 * seen[key]), textcoords="offset points",
                            fontsize=5.0, color=INK if x["pareto"] == "1" else INK_MUTED, zorder=7)
                seen[key] += 1
            for get, setter, lim in ((ax.get_xlim, ax.set_xlim, 0.01), (ax.get_ylim, ax.set_ylim, 0.01)):
                lo, hi = get()
                if hi - lo < lim:
                    c = (lo + hi) / 2
                    setter(c - lim / 2, c + lim / 2)
                lo, hi = get()
                pad = (hi - lo) * 0.08
                setter(lo - pad, hi + pad)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.grid(color=GRID, linewidth=0.5, zorder=0)
            ax.set_axisbelow(True)
            if xs[0]["R_reliable"] == "0":
                ax.text(0.97, 0.03, "$\\dagger$", ha="right", va="bottom", fontsize=7, color=INK_MUTED,
                        transform=ax.transAxes)

    handles = [Line2D([], [], color=INK_MUTED, marker="o", linestyle="-", linewidth=1.0, markersize=4.2,
                      markeredgecolor="white", markeredgewidth=0.5, label="Pareto-optimal $n$ (front)"),
               Line2D([], [], color=INK_MUTED, marker="o", linestyle="none", markersize=3.6,
                      markerfacecolor="white", markeredgewidth=0.7, label="dominated $n$"),
               Line2D([], [], color=INK, marker="o", linestyle="none", markersize=8.5, markerfacecolor="none",
                      markeredgewidth=0.7, label="compromise (closest to $G = R = 1$)"),
               Line2D([], [], color=INK_MUTED, marker="D", linestyle="none", markersize=8.0,
                      markerfacecolor="none", markeredgewidth=0.6, label="KFB$_{0.5}$ $n^{*}$")]
    fig.tight_layout(rect=(0, 0.075, 1, 0.97), h_pad=1.0, w_pad=0.8)
    fig.suptitle(f"{METRIC_LABEL[metric]}: acquisition vs. retention over data size $n$ (%)", fontsize=7.5,
                 color=INK, y=0.995)
    fig.text(0.5, 0.07, "retention $R = 1 - F$ (mean over five seeds)", ha="center", va="center",
             fontsize=6.5, color=INK)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=5.8,
               bbox_to_anchor=(0.5, 0.018), handlelength=2.0, columnspacing=1.0, labelcolor=INK)
    fig.text(0.5, 0.0, "$G$ is not clipped at 1.  $\\dagger$ R rests on a handful of samples "
             "(base score < 0.01 on a retention task).", ha="center", va="bottom", fontsize=5.4, color=INK_MUTED)
    sfx = "" if metric == "codebleu" else f"_{metric}"
    fig.savefig(OUT / f"kfb_pareto{sfx}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"kfb_pareto{sfx}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"kfb_pareto{sfx}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", nargs="+", default=["all"], choices=list(METRIC_LABEL) + ["all"])
    args = ap.parse_args()
    metrics = list(METRIC_LABEL) if "all" in args.metric else list(dict.fromkeys(args.metric))
    pts = read()
    for metric in metrics:
        plot(pts, metric)


if __name__ == "__main__":
    main()
