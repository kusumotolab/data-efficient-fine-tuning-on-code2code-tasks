#!/usr/bin/env python3
"""Pareto-optimal data sizes n for the two objectives acquisition G and retention R (= 1 - forgetting F).

Per metric and model x FT task, the points (G_raw(n), R(n)) (mean over five seeds) of the
candidates n = 10..60 % (as for the KFB n*; 0 % has G = 0 and 100 % has no R) are compared;
both are "higher is better".
  n is dominated by n' <=> G_raw(n') >= G_raw(n) and R(n') >= R(n), one of them strictly
  Pareto-optimal (pareto = 1) <=> dominated by no n'
  - G is the unclipped G_raw = (S_ft - S_base) / (S_ref - S_base) (clipping creates many ties at 1).
    G_raw increases with the target score S_ft, so the Pareto set equals the one of (S_ft, R).
  - R is the mean of R_j over the retention tasks (the default aggregate=mean of kfb_analysis.py).
Also reported
  pareto_cost   : Pareto-optimal for the three objectives (G_raw, R, -n), i.e. smaller data is better too
  n_seed_pareto : number of seeds for which n is Pareto-optimal in (G_raw, R) (robustness)
  dominated_by  : the n' that dominate n (seed means)
  dist_ideal    : distance to the ideal point (G, R) = (1, 1): sqrt((1 - min(G_raw, 1))^2 + (1 - R)^2)
  compromise    : 1 for the Pareto-optimal n with the smallest dist_ideal (equal weight on G and R)
  kfb_nstar     : 1 for the KFB_0.5 n* (kfb_nstar.py)
  nstar_alphas  : range of alpha (0.05..0.95) for which n is the KFB_alpha n*; empty if none
  R_reliable    : 0 if R rests on the few samples the base model scores on (em, css; see kfb_components.py)

Input : outputs/kfb_seed{sfx}.csv, kfb_nstar{sfx}.csv (sfx is "" for CodeBLEU and "_{metric}" otherwise)
Output: outputs/kfb_pareto.csv (per metric, model, ft_task, rate)
usage : python -m analysis.kfb_pareto
"""
import csv
import statistics as st
from collections import defaultdict

from analysis.kfb_analysis import METRICS, NEAR_ZERO
from analysis.kfb_components import load
from analysis.kfb_nstar import MODELS, OUT, SHORT, TASKS, suffix

KFB_ALPHA = "0.5"


def dominates(a, b):
    """Does a dominate b (>= in every objective and > in at least one)?"""
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def front(points):
    """{n: objectives} -> set of Pareto-optimal n."""
    return {n for n, p in points.items() if not any(dominates(q, p) for m, q in points.items() if m != n)}


def nstar_table(metric):
    """(model, ft) -> {alpha(str): n*}."""
    d = defaultdict(dict)
    with (OUT / f"kfb_nstar{suffix(metric)}.csv").open(encoding="utf-8") as f:
        for x in csv.DictReader(f):
            d[(x["model"], x["ft_task"])][x["alpha"]] = int(x["n_star"])
    return d


def alpha_range(alphas):
    if not alphas:
        return ""
    a = sorted(float(x) for x in alphas)
    return f"{a[0]:g}-{a[-1]:g}" if len(a) > 1 else f"{a[0]:g}"


def main():
    cols = ["metric", "model", "ft_task", "rate", "G_raw", "G", "R", "F", "pareto", "pareto_cost", "n_seed_pareto",
            "n_seed", "dominated_by", "dist_ideal", "compromise", "kfb_nstar", "nstar_alphas", "R_reliable"]
    rows, summary = [], []
    for metric in METRICS:
        d, ns = load(metric), nstar_table(metric)
        for model in MODELS:
            for ft in TASKS:
                cell = {n: d[(model, ft, n)] for n in sorted({k[2] for k in d if k[:2] == (model, ft)})}
                if not cell:
                    continue
                mean = {n: (st.mean(x["G_raw"] for x in xs), st.mean(x["R"] for x in xs)) for n, xs in cell.items()}
                par = front(mean)
                par_cost = front({n: (g, r, -n) for n, (g, r) in mean.items()})
                seeds = sorted(set.intersection(*({x["seed"] for x in xs} for xs in cell.values())))
                seed_front = [front({n: next((x["G_raw"], x["R"]) for x in xs if x["seed"] == s)
                                     for n, xs in cell.items()}) for s in seeds]
                dist = {n: ((1 - min(g, 1.0)) ** 2 + (1 - r) ** 2) ** 0.5 for n, (g, r) in mean.items()}
                comp = min(par, key=lambda n: (dist[n], n))
                nst = ns.get((model, ft), {})
                reliable = int(all(st.mean(x[f"Sbase_{ev}"] for x in xs) >= NEAR_ZERO
                                   for xs in cell.values() for ev in xs[0]["others"]))
                for n, (g, r) in mean.items():
                    rows.append(dict(
                        metric=metric, model=model, ft_task=ft, rate=n, G_raw=g, G=min(max(g, 0.0), 1.0), R=r,
                        F=1 - r, pareto=int(n in par), pareto_cost=int(n in par_cost),
                        n_seed_pareto=sum(n in f for f in seed_front), n_seed=len(seeds),
                        dominated_by="/".join(str(m) for m in mean if m != n and dominates(mean[m], mean[n])),
                        dist_ideal=dist[n], compromise=int(n == comp), kfb_nstar=int(nst.get(KFB_ALPHA) == n),
                        nstar_alphas=alpha_range([a for a, b in nst.items() if b == n]), R_reliable=reliable))
                summary.append(dict(metric=metric, model=model, ft=ft, front=sorted(par), front_cost=sorted(par_cost),
                                    comp=comp, nstar=nst.get(KFB_ALPHA), reliable=reliable,
                                    nstar_alpha_all=sorted(set(nst.values())), robust=sorted(
                                        n for n in par if 2 * sum(n in f for f in seed_front) > len(seeds))))

    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    with (OUT / "kfb_pareto.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(fmt(r[c]) for c in cols) + "\n")

    # summary
    j = lambda xs: ",".join(map(str, xs))
    for metric in METRICS:
        print(f"[{metric}]  Pareto-optimal n (%); * = R rests on a few samples")
        print("  %-20s %-20s %-14s %-16s %8s %6s  %s" % ("", "front (G,R)", "majority seeds", "front (G,R,-n)",
                                                          "compromise", "KFB n*", "n* over alpha"))
        for s in (x for x in summary if x["metric"] == metric):
            print("  %-20s %-20s %-16s %-18s %6d %6s  %s" % (
                f'{SHORT[s["model"]]} {s["ft"]}{"" if s["reliable"] else "*"}', j(s["front"]), j(s["robust"]),
                j(s["front_cost"]), s["comp"], s["nstar"], j(s["nstar_alpha_all"])))
        print()

    print("per metric (over model x task)")
    print("  %-14s %6s %12s %16s %18s %20s" % ("metric", "cells", "mean front size", "single-point front",
                                               "KFB n* on front", "front n never n*"))
    for metric in METRICS:
        ss = [s for s in summary if s["metric"] == metric]
        unreach = sum(len(set(s["front"]) - set(s["nstar_alpha_all"])) for s in ss)
        print("  %-14s %6d %12.2f %16s %18s %20d" % (
            metric, len(ss), st.mean(len(s["front"]) for s in ss), f'{sum(len(s["front"]) == 1 for s in ss)}/{len(ss)}',
            f'{sum(s["nstar"] in s["front"] for s in ss)}/{len(ss)}', unreach))
    print(f"-> {OUT}/kfb_pareto.csv")


if __name__ == "__main__":
    main()
