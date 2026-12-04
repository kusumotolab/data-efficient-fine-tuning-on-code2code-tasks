#!/usr/bin/env python3
"""Data size n* that maximises KFB_alpha(n) (definitions as in kfb_score.py / kfb_analysis.py).

  KFB_alpha(n) = ( alpha / G(n) + (1 - alpha) / R(n) )^{-1}, 0 if G(n) = 0 or R(n) = 0
  G(n)   = clip( (mean_T(n) - mean_T(0)) / (S_T^ref - mean_T(0)), 0, 1 )
  F_j(n) = sum_i max(0, s_{j,i}(0) - s_{j,i}(n)) / sum_i s_{j,i}(0),  R_j(n) = 1 - F_j(n)
  R(n)   = (1/m) sum_j R_j(n)
  n*     = argmax_n KFB_alpha(n)

  - s is the per-sample score (default CodeBLEU; --metric as in kfb_analysis.py) and mean_ its
    mean. S_T^ref is the mean per-sample score of the full-data FT model (seed 42), so that the
    numerator and denominator of G are on the same scale (slightly different from corpus CodeBLEU).
  - Candidates are n = 10..60 %. n = 0 has G = 0, hence KFB = 0; full data (100 %) has no
    cross-task evaluation, so R is undefined there.
  - KFB_alpha(n) is computed per seed and averaged over the five seeds; n* maximises the mean.
    Also reported: the number of seeds whose own argmax equals n* (n_seed_agree) and the data
    sizes whose mean KFB is at least KFB(n*) - SD(n*) (near_opt: not distinguishable from n*
    given the seed variation).
  - Retention tasks j as in kfb_analysis.py (refactoring results with a prompt different from
    the base model are excluded).

Input : outputs/kfb_seed{sfx}.csv (kfb_analysis.py with the defaults alpha=0.5, mean, tol=0;
        sfx is "" for CodeBLEU and "_{metric}" otherwise)
Output: outputs/kfb_nstar{sfx}.csv        (n* for alpha = 0.05..0.95)
        outputs/kfb_nstar_curve{sfx}.csv  (mean and SD over seeds of KFB_alpha(n), alpha in {0.25, 0.5, 0.75})
usage : python -m analysis.kfb_nstar [--metric codebleu ...|all]
"""
import argparse
import csv
import statistics as st
from collections import defaultdict

from analysis.kfb_analysis import METRICS
from analysis.kfb_score import weighted_harmonic
from common.config import MODEL_SHORT as SHORT, MODELS, OUTPUT_DIR as OUT, TASKS

ALPHAS = [round(0.05 * k, 2) for k in range(1, 20)]
CURVE_ALPHAS = (0.25, 0.5, 0.75)


def suffix(metric):
    return "" if metric == "codebleu" else f"_{metric}"


def load(sfx=""):
    """(model, ft) -> {rate: [(seed, G, R)]}; R is the mean of R_j over the retention tasks."""
    d = defaultdict(lambda: defaultdict(list))
    with (OUT / f"kfb_seed{sfx}.csv").open(encoding="utf-8") as f:
        for x in csv.DictReader(f):
            rj = [float(x[f"R_{ev}"]) for ev in x["others"].split("+")]
            g, r = float(x["G"]), st.mean(rj)
            # consistency check against the stored KFB (alpha = 0.5)
            assert abs(weighted_harmonic(g, r, 0.5) - float(x["KFB"])) < 1e-3, x
            d[(x["model"], x["ft_task"])][int(x["rate"])].append((int(x["seed"]), g, r))
    return d


def nstar(by_rate, alpha):
    kfb = {n: {s: weighted_harmonic(g, r, alpha) for s, g, r in xs} for n, xs in by_rate.items()}
    mean = {n: st.mean(v.values()) for n, v in kfb.items()}
    sd = {n: st.stdev(v.values()) if len(v) > 1 else 0.0 for n, v in kfb.items()}
    best = max(mean, key=lambda n: (mean[n], -n))   # ties: the smaller data size
    seeds = set.intersection(*(set(v) for v in kfb.values()))
    seed_best = [max(kfb, key=lambda n: (kfb[n][s], -n)) for s in sorted(seeds)]
    near = sorted(n for n in mean if mean[n] >= mean[best] - sd[best])
    return best, mean, sd, seed_best, near


def main():
    ap = argparse.ArgumentParser(description="n* = argmax_n KFB_alpha(n)")
    ap.add_argument("--metric", nargs="+", default=["codebleu"], choices=list(METRICS) + ["all"])
    args = ap.parse_args()
    metrics = list(METRICS) if "all" in args.metric else list(dict.fromkeys(args.metric))
    for i, metric in enumerate(metrics):
        if i:
            print()
        run(metric)


def run(metric):
    sfx = suffix(metric)
    d = load(sfx)
    keys = sorted(d, key=lambda k: (MODELS.index(k[0]), TASKS.index(k[1])))

    with (OUT / f"kfb_nstar{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write("alpha,model,ft_task,n_star,KFB_mean,KFB_std,G_mean,R_mean,n_seed_agree,n_seed,seed_argmax,near_opt\n")
        for a in ALPHAS:
            for k in keys:
                best, mean, sd, seed_best, near = nstar(d[k], a)
                xs = d[k][best]
                f.write("%g,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%d,%d,%s,%s\n" % (
                    a, k[0], k[1], best, mean[best], sd[best], st.mean(g for _, g, _ in xs),
                    st.mean(r for _, _, r in xs), seed_best.count(best), len(seed_best),
                    "/".join(map(str, seed_best)), "/".join(map(str, near))))

    with (OUT / f"kfb_nstar_curve{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write("alpha,model,ft_task,rate,KFB_mean,KFB_std,is_n_star\n")
        for a in CURVE_ALPHAS:
            for k in keys:
                best, mean, sd, _, _ = nstar(d[k], a)
                for n in sorted(mean):
                    f.write("%g,%s,%s,%d,%.4f,%.4f,%d\n" % (a, k[0], k[1], n, mean[n], sd[n], n == best))

    print(f"[{metric}] n* = argmax_n KFB_alpha(n)   (alpha=0.5; near_opt = n with mean KFB >= KFB(n*) - SD)")
    print("  %-18s %4s %7s %7s %7s %10s  %s" % ("", "n*", "KFB", "G", "R", "seed_agree", "near_opt"))
    for k in keys:
        best, mean, sd, seed_best, near = nstar(d[k], 0.5)
        xs = d[k][best]
        print("  %-18s %3d%% %.3f±%.3f %.3f %.3f %6d/%d    %s" % (
            f"{SHORT[k[0]]} {k[1]}", best, mean[best], sd[best], st.mean(g for _, g, _ in xs),
            st.mean(r for _, _, r in xs), seed_best.count(best), len(seed_best), ",".join(map(str, near))))
    print("\nn* (%) for other values of alpha")
    print("  %-18s" % "alpha" + "".join("%5g" % a for a in ALPHAS))
    for k in keys:
        print("  %-18s" % f"{SHORT[k[0]]} {k[1]}" + "".join("%5d" % nstar(d[k], a)[0] for a in ALPHAS))
    print(f"-> {OUT}/kfb_nstar{sfx}.csv, kfb_nstar_curve{sfx}.csv")


if __name__ == "__main__":
    main()
