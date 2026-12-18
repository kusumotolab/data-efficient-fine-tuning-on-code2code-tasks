#!/usr/bin/env python3
"""Scores of every in-task run, Friedman tests and the full-data comparison.

The score of a model is the arithmetic mean of its per-sample scores over all test samples, the
same aggregation as in the non-inferiority tests of RQ1 and RQ2. For random and consistency, it
is also averaged over the five seeds. The corpus-level blocks of the result files are not used.

Input : results/{CRF,CTrans,refactor}/{per-sample dir}/*.json (per-sample scores)
Output (outputs/)
  sample_mean_scores.csv  task, model, method, rate, metric, mean, std, n_seed
                      (random / consistency: mean and SD over the five seeds;
                       rate 100 = full-data FT, method "base" rate 0 = zero-shot model)
  friedman_all.csv    task, hypothesis, metric, n, k, chi2, p_raw, p_holm, W, mean_range
                      H_M: treatments = 4 selection methods, blocks = model x rate (n = 18)
                      H_R: treatments = 6 rates (10-60 %), blocks = model x method (n = 12)
                      Holm over the three tasks per (metric, hypothesis); W = chi2 / (n (k - 1))
                      mean_range: range (max - min) over the treatments, averaged over the blocks
                      Scores are rounded to 10 decimals before ranking, so that floating-point
                      noise does not break ties
  baseline_100.csv    task, model, metric, value (full-data FT)
  relative_random.csv task, model, rate, metric, relative_pct (random r % / full-data FT x 100)
  reach95.csv         task, model, metric, min_rate (smallest rate reaching 95 % of full-data FT)
  prose_stats.txt     descriptive statistics of the differences between selection methods
usage: python -m analysis.scores_and_friedman [--jobs 8]
"""
import argparse
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.stats import friedmanchisquare

from common.config import (FULL_RATE, FULL_SEED, MODELS, OUTPUT_DIR as OUT, RATES, SEEDED_STRATEGIES as SEEDED,
                           SEEDS, TASK_NAME, base_name, result_name)
from common.results import holm, sample_mean

TASKS = list(TASK_NAME.items())
METHODS = ["random", "consistency", "complexity", "dual"]
# metrics in output order (em is reported for the full-data model only)
METRICS = ["codebleu", "crystalbleu", "codebertscore", "syntax", "css", "mi", "em"]
FRIEDMAN_METRICS = ["codebleu", "crystalbleu", "codebertscore", "syntax", "css", "mi"]


def fname(model, method, rate, seed=None):
    return result_name(model, method, rate, seed)


def names_of(model):
    """File names of every in-task run of one model."""
    names = [base_name(model), fname(model, "random", FULL_RATE, FULL_SEED)]
    for method in METHODS:
        for rate in RATES:
            names += [fname(model, method, rate, s) for s in (SEEDS if method in SEEDED else [None])]
    return names


def load(job):
    return job, sample_mean(*job)


def load_all(jobs):
    """{(task_dir, metric, file name): mean per-sample score}; missing files are left out."""
    todo = [(task_dir, metric, name) for task_dir, _ in TASKS for metric in METRICS
            for model in MODELS for name in names_of(model)]
    with Pool(jobs) as pool:
        loaded = {j: v for j, v in pool.imap_unordered(load, todo, chunksize=4) if v is not None}
    for task_dir, _ in TASKS:    # every model must be averaged over the same test set
        sizes = {n for (t, _, _), (n, _) in loaded.items() if t == task_dir}
        if len(sizes) > 1:
            raise ValueError(f"{task_dir}: different numbers of test samples {sorted(sizes)}")
    return {j: mean for j, (_, mean) in loaded.items()}


def main():
    # ---------------------------------------------------------------- aggregation
    OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=8, help="processes that read the result files")
    values = load_all(ap.parse_args().jobs)

    def value_of(task_dir, metric, name):
        return values.get((task_dir, metric, name))

    scores, baseline, zeroshot = {}, {}, {}

    for task_dir, task in TASKS:
        for model in MODELS:
            for metric in METRICS:
                v = value_of(task_dir, metric, base_name(model))
                if v is not None:
                    zeroshot[(task, model, metric)] = v
                v = value_of(task_dir, metric, fname(model, "random", FULL_RATE, FULL_SEED))
                if v is not None:
                    baseline[(task, model, metric)] = v
                for method in METHODS:
                    for rate in RATES:
                        if method in SEEDED:
                            vals = [value_of(task_dir, metric, fname(model, method, rate, s))
                                    for s in SEEDS]
                            vals = [x for x in vals if x is not None]
                        else:
                            v = value_of(task_dir, metric, fname(model, method, rate))
                            vals = [] if v is None else [v]
                        if not vals:
                            print("[warn] missing: %s %s %s %d %s"
                                  % (task, model, method, rate, metric), file=sys.stderr)
                            continue
                        a = np.array(vals, dtype=float)
                        scores[(task, model, method, rate, metric)] = (
                            round(float(a.mean()), 10),
                            float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                            len(a))
        print("[info] aggregated %s" % task, file=sys.stderr)

    with (OUT / "sample_mean_scores.csv").open("w", encoding="utf-8") as f:
        f.write("task,model,method,rate,metric,mean,std,n_seed\n")
        for (task, model, method, rate, metric), (m, s, n) in sorted(scores.items()):
            f.write("%s,%s,%s,%d,%s,%.10f,%.10f,%d\n" % (task, model, method, rate, metric, m, s, n))
        for (task, model, metric), v in sorted(baseline.items()):
            f.write("%s,%s,random,100,%s,%.10f,0.0000000000,1\n" % (task, model, metric, v))
        for (task, model, metric), v in sorted(zeroshot.items()):
            f.write("%s,%s,base,0,%s,%.10f,0.0000000000,1\n" % (task, model, metric, v))

    # ---------------------------------------------------------------- Friedman
    fried = {}
    for metric in FRIEDMAN_METRICS:
        for hyp in ["H_M", "H_R"]:
            for _, task in TASKS:
                if hyp == "H_M":      # treatments = 4 methods, blocks = model x rate (n = 18)
                    blocks = [(m, r) for m in MODELS for r in RATES]
                    cols = [[scores[(task, m, me, r, metric)][0] for (m, r) in blocks]
                            for me in METHODS]
                    n, k = len(blocks), len(METHODS)
                else:                 # treatments = 6 rates, blocks = model x method (n = 12)
                    blocks = [(m, me) for m in MODELS for me in METHODS]
                    cols = [[scores[(task, m, me, r, metric)][0] for (m, me) in blocks]
                            for r in RATES]
                    n, k = len(blocks), len(RATES)
                chi2, p = friedmanchisquare(*cols)
                fried[(metric, hyp, task)] = dict(chi2=float(chi2), p_raw=float(p),
                                                  W=float(chi2) / (n * (k - 1)), n=n, k=k,
                                                  mean_range=float(np.ptp(np.array(cols), axis=0).mean()))
    for metric in FRIEDMAN_METRICS:
        for hyp in ["H_M", "H_R"]:
            keys = [(metric, hyp, t) for _, t in TASKS]
            for key, p in zip(keys, holm([fried[k]["p_raw"] for k in keys])):
                fried[key]["p_holm"] = p

    with (OUT / "friedman_all.csv").open("w", encoding="utf-8") as f:
        f.write("task,hypothesis,metric,n,k,chi2,p_raw,p_holm,W,mean_range\n")
        for _, task in TASKS:
            for hyp in ["H_M", "H_R"]:
                for metric in FRIEDMAN_METRICS:
                    r = fried[(metric, hyp, task)]
                    f.write("%s,%s,%s,%d,%d,%.4f,%.6g,%.6g,%.4f,%.6f\n"
                            % (task, hyp, metric, r["n"], r["k"], r["chi2"],
                               r["p_raw"], r["p_holm"], r["W"], r["mean_range"]))

    # ---------------------------------------------------------------- baseline / relative
    with (OUT / "baseline_100.csv").open("w", encoding="utf-8") as f:
        f.write("task,model,metric,value\n")
        for _, task in TASKS:
            for model in MODELS:
                for metric in FRIEDMAN_METRICS + ["em"]:
                    v = baseline.get((task, model, metric))
                    if v is not None:
                        f.write("%s,%s,%s,%.6f\n" % (task, model, metric, v))

    rel = {}
    with (OUT / "relative_random.csv").open("w", encoding="utf-8") as f:
        f.write("task,model,rate,metric,relative_pct\n")
        for _, task in TASKS:
            for model in MODELS:
                for metric in FRIEDMAN_METRICS:
                    b = baseline.get((task, model, metric))
                    if not b:
                        continue
                    for rate in [0] + RATES:
                        v = (zeroshot.get((task, model, metric)) if rate == 0
                             else scores[(task, model, "random", rate, metric)][0])
                        if v is None:
                            continue
                        rel[(task, model, rate, metric)] = 100.0 * v / b
                        f.write("%s,%s,%d,%s,%.4f\n" % (task, model, rate, metric, 100.0 * v / b))

    with (OUT / "reach95.csv").open("w", encoding="utf-8") as f:
        f.write("task,model,metric,min_rate\n")
        for _, task in TASKS:
            for model in MODELS:
                for metric in FRIEDMAN_METRICS:
                    hit = next((r for r in RATES
                                if rel.get((task, model, r, metric), 0) >= 95.0), None)
                    f.write("%s,%s,%s,%s\n" % (task, model, metric, hit if hit else ">60"))

    # ---------------------------------------------------------------- differences on the raw scale
    lines = []
    for _, task in TASKS:
        spreads, gaps, best_counts, tie = [], [], defaultdict(int), 0
        spreads30 = []
        for model in MODELS:
            for rate in RATES:
                vals = {me: scores[(task, model, me, rate, "codebleu")][0] for me in METHODS}
                spread = max(vals.values()) - min(vals.values())
                spreads.append((spread, model, rate))
                if rate >= 30:
                    spreads30.append(spread)
                gaps.append((max(vals.values()) - vals["random"], model, rate))
                top = max(vals.values())
                winners = [me for me, v in vals.items() if abs(v - top) < 1e-12]
                if len(winners) == 1:
                    best_counts[winners[0]] += 1
                else:
                    tie += 1
        sp = np.array([s for s, _, _ in spreads])
        gp = np.array([g for g, _, _ in gaps])
        lines.append("== %s (CodeBLEU, 18 conditions = 3 models x 6 rates) ==" % task)
        lines.append("  spread over the 4 methods: mean=%.4f max=%.4f (max at %s %d%%)"
                     % (sp.mean(), sp.max(), max(spreads)[1], max(spreads)[2]))
        lines.append("  rates >= 30%%: mean=%.4f max=%.4f"
                     % (np.mean(spreads30), np.max(spreads30)))
        lines.append("  best method - random: mean=%.4f max=%.4f (max at %s %d%%)"
                     % (gp.mean(), gp.max(), max(gaps)[1], max(gaps)[2]))
        lines.append("  times uniquely best: %s (conditions with a tie: %d)" % (dict(best_counts), tie))
        for model in MODELS:
            v10 = scores[(task, model, "random", 10, "codebleu")][0]
            v60 = scores[(task, model, "random", 60, "codebleu")][0]
            lines.append("  random CodeBLEU %s: 10%%=%.4f 60%%=%.4f diff=%+.4f"
                         % (model, v10, v60, v60 - v10))
        for model in MODELS:
            vs = ["%d%%=%.4f" % (r, scores[(task, model, "complexity", r, "codebleu")][0])
                  for r in RATES]
            lines.append("  complexity CodeBLEU %s: %s" % (model, " ".join(vs)))

    for label, tasklist in [("CRF+CTrans", ["refinement", "translation"]),
                            ("3tasks", ["refinement", "translation", "refactoring"])]:
        gaps, best_counts, tie = [], defaultdict(int), 0
        for task in tasklist:
            for model in MODELS:
                for rate in RATES:
                    vals = {me: scores[(task, model, me, rate, "codebleu")][0] for me in METHODS}
                    gaps.append(max(vals.values()) - vals["random"])
                    top = max(vals.values())
                    winners = [me for me, v in vals.items() if abs(v - top) < 1e-12]
                    if len(winners) == 1:
                        best_counts[winners[0]] += 1
                    else:
                        tie += 1
        g = np.array(gaps)
        lines.append("== %s (%d conditions) ==" % (label, len(gaps)))
        lines.append("  best method - random: mean=%.4f max=%.4f" % (g.mean(), g.max()))
        lines.append("  times uniquely best: %s (ties: %d)" % (dict(best_counts), tie))

    best_rates, tie = defaultdict(int), 0
    for _, task in TASKS:
        for model in MODELS:
            for method in METHODS:
                vals = {r: scores[(task, model, method, r, "codebleu")][0] for r in RATES}
                winners = [r for r, v in vals.items() if abs(v - max(vals.values())) < 1e-12]
                if len(winners) == 1:
                    best_rates[winners[0]] += 1
                else:
                    tie += 1
    lines.append("== 3tasks (CodeBLEU, 36 conditions = 3 tasks x 3 models x 4 methods) ==")
    lines.append("  times a rate is uniquely best: %s (ties: %d)"
                 % (", ".join("%d%%: %d" % (r, best_rates[r]) for r in RATES), tie))

    (OUT / "prose_stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n-> written to %s" % OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
