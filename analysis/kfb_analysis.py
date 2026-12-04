#!/usr/bin/env python3
"""KFB (Knowledge-Forgetting Balance) of every fine-tuning run (definitions: analysis/kfb_score.py).

--metric selects the evaluation metric (default CodeBLEU; several or "all" allowed). Below, S / s
are the per-sample scores of that metric.

When model m is fine-tuned on task t with r % of the data (seed s)
  G   (acquisition): share of the full-data FT improvement on the target task, clipped to [0, 1]
                     G = (S_t(r) - S_t(base)) / (S_t(full) - S_t(base)), S = mean per-sample score
  F_o (forgetting) : on another task o, the per-sample drops summed and divided by the base sum
                     F_o = sum_i max(0, s_i(base) - s_i(ft) - tol) / sum_i s_i(base)
                     (unlike a difference of means, a gain on one sample cannot cancel a loss
                     on another)
  R   (retention)  : 1 - F_o averaged over the other tasks (--aggregate min: the worst task)
  KFB              : weighted harmonic mean of G and R, 1 / (alpha/G + (1-alpha)/R); 0 if either is 0
  BFE              : KFB / (1 + T/tau); by default tau = full-data FT time of the model x task
                     (T/tau = C of balance_score.py); --tau-hours fixes tau (hours) and uses
                     measured times only (empty otherwise)
  also reported: P_o (positive transfer, BWT+), meanBWT_o (difference of means), Sbase_o (mean
  base score on the retention task); for CodeBLEU, the retention of every CodeBLEU component.

Metrics (all "higher is better"; F and P assume scores in [0, 1], so values are divided by scale)
  codebleu      results/{t}/codebleu_sample_score   codebleu           (calculate_codebleu_per_sample)
  codebertscore results/{t}/codebertscore           codebertscore_f1
  crystalbleu   results/{t}/crystalbleu_score       crystalbleu
  em            results/{t}/exact_match_score       exact_match        (0/1)
  syntax        results/{t}/syntax_valid_score      syntax_valid       (0/1)
  mi            results/{t}/mi_score                mi / 100           (Maintainability Index, 0-100)
  css           results/{t}/code_smell_score        css / 10           (Code Smell Score, 0-10; 0 if unparsable)
  Caveat: for metrics on which the base model scores almost 0 on a retention task (em; css,
  because nearly all base outputs are unparsable) the denominator of F is made of a handful of
  samples. Keeping them gives R = 1, losing them R ~ 0, so R reflects chance rather than the
  amount of forgetting (see Sbase_o). A base sum of 0 gives F = 0, R = 1. A warning is printed
  when the mean base score on a retention task is below NEAR_ZERO. G is undefined when the
  full-data FT model does not beat the base model (S_t(full) <= S_t(base)); such a model x
  task is skipped.

Input : results/{task}/{dir}/*.json and results/{eval}_ft-{ft}/{dir}/*.json (a missing cross-task
        result is left out of R with a warning). target_ref is the mean per-sample score of the
        full-data FT model (seed 42). Refactoring results whose prompt differs from the base
        model are not used for R (as in balance_score.py).
Output: outputs/kfb_seed{sfx}.csv   (per model, ft_task, rate, seed)
        outputs/kfb_score{sfx}.csv  (mean over seeds)
        outputs/kfb_best{sfx}.csv   (data size with the highest KFB / BFE per alpha and aggregate)
        sfx is "" for CodeBLEU and "_{metric}" otherwise (e.g. _codebertscore)
usage : python -m analysis.kfb_analysis [--metric codebleu ...|all] [--alpha 0.5] [--aggregate mean]
                                        [--tol 0] [--tau-hours H] [--n-bootstrap 0] [--strategy random]
"""
import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np

from analysis.ft_cost import cost_table, load_times
from analysis.kfb_score import COMPONENTS, component_retention, kfb_score, weighted_harmonic
from common.config import (FULL_SEED, MODELS, MODEL_SHORT as SHORT, OUTPUT_DIR as OUT, RATES,
                           RESULTS_DIR as RESULTS, SEEDS, TASKS)
from common.metrics import METRICS as METRIC_DEFS
from common.results import prompt_version

ALPHAS = (0.25, 0.5, 0.75)
AGGREGATES = ("mean", "min")
# metric -> (directory under results/{task}/, per-sample key, divisor)
METRICS = {m: (METRIC_DEFS[m].sample_dir, METRIC_DEFS[m].sample_key, METRIC_DEFS[m].scale)
           for m in ["codebleu", "codebertscore", "crystalbleu", "em", "syntax", "mi", "css"]}
NEAR_ZERO = 0.01   # mean base score on a retention task below this: R rests on a few samples (warning)


@lru_cache(maxsize=None)
def load_samples(metric, task_dir, name):
    """({component: np.array}, tuple of ids), or None if the file is missing.
    CodeBLEU also reads its components; other metrics give {metric: ...} only."""
    mdir, key, scale = METRICS[metric]
    p = RESULTS / task_dir / mdir / name
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    ids = tuple(s["id"] for s in d["samples"])
    keys = COMPONENTS if metric == "codebleu" else (key,)
    out = {k: np.array([float(s[k]) for s in d["samples"]], float) / scale for k in keys}
    if metric != "codebleu":
        out = {metric: out[key]}
    return out, ids


def paired(metric, task_dir_base, task_dir_ft, base_name, ft_name):
    b, f = load_samples(metric, task_dir_base, base_name), load_samples(metric, task_dir_ft, ft_name)
    if b is None or f is None:
        return None
    if b[1] != f[1]:
        raise ValueError(f"sample ids differ: {task_dir_base}/{base_name} vs {task_dir_ft}/{ft_name}")
    return b[0], f[0]


def main():
    ap = argparse.ArgumentParser(description="KFB score over model x ft_task x rate x seed")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight on acquisition G (0.5 = equal)")
    ap.add_argument("--aggregate", default="mean", choices=AGGREGATES, help="R over retention tasks")
    ap.add_argument("--tol", type=float, default=0.0, help="per-sample drops <= tol are noise")
    ap.add_argument("--tau-hours", type=float, default=None,
                    help="fixed tau for BFE (hours); default: tau = full-data FT time of each model x task")
    ap.add_argument("--n-bootstrap", type=int, default=0, help=">0 for a per-run 95%% bootstrap CI")
    ap.add_argument("--strategy", default="random")
    ap.add_argument("--metric", nargs="+", default=["codebleu"], choices=list(METRICS) + ["all"],
                    help="evaluation metric(s); all = every metric")
    args = ap.parse_args()
    metrics = list(METRICS) if "all" in args.metric else list(dict.fromkeys(args.metric))
    for i, metric in enumerate(metrics):
        if i:
            print()
        run(metric, args)


def run(metric, args):
    M = metric   # key of the score in load_samples() (for CodeBLEU next to its components)
    sfx = "" if metric == "codebleu" else f"_{metric}"
    if args.alpha != 0.5:
        sfx += f"_a{args.alpha:g}"
    if args.aggregate != "mean":
        sfx += f"_{args.aggregate}"
    if args.tol:
        sfx += f"_tol{args.tol:g}"
    if args.tau_hours is not None:
        sfx += f"_tau{args.tau_hours:g}h"
    if args.strategy != "random":
        sfx += f"_{args.strategy}"

    times = load_times()
    C, csrc = cost_table(times)   # T(r)/T(full) of random (similar for other strategies of the same size)
    warn = []

    def warn_once(msg):
        if msg not in warn:
            warn.append(msg)

    rows = []
    for model in MODELS:
        base_name = f"{model}_base.json"
        for ft in TASKS:
            tgt = paired(metric, ft, ft, base_name, f"{model}_lora_random_100_seed{FULL_SEED}.json")
            if tgt is None:
                warn_once(f"{model} {ft}: no per-sample base/full-data scores, skipped")
                continue
            target_ref = float(tgt[1][M].mean())
            others = [ev for ev in TASKS if ev != ft]
            for r in RATES:
                for s in SEEDS:
                    name = f"{model}_lora_{args.strategy}_{r}_seed{s}.json"
                    pt = paired(metric, ft, ft, base_name, name)
                    if pt is None:
                        continue
                    rb, rf, rbc, rfc = {}, {}, {}, {}
                    for ev in others:
                        cross = f"{ev}_ft-{ft}"
                        pr = paired(metric, ev, cross, base_name, name)
                        if pr is None:
                            warn_once(f"{SHORT[model]} {cross}: no per-sample scores; excluded from R")
                            continue
                        if ev == "refactor":
                            bv = prompt_version(RESULTS / ev / "codebleu_score" / base_name)
                            cv = prompt_version(RESULTS / cross / "codebleu_score" / name)
                            if bv != cv:
                                warn_once(f"{SHORT[model]} {cross}: prompt differs from the base model "
                                          f"(base={bv}, cross={cv}); excluded from R")
                                continue
                        rb[ev], rf[ev] = pr[0][M], pr[1][M]
                        rbc[ev], rfc[ev] = pr
                        if rb[ev].mean() < NEAR_ZERO:
                            warn_once(f"{SHORT[model]} {cross}: mean base score {rb[ev].mean():.4f} (< {NEAR_ZERO}); "
                                      f"R_{ev} rests on the few samples the base model scores on (swings 0/1)")
                    if not rb:
                        continue

                    if args.tau_hours is None:
                        ft_hours, tau = (C[(model, ft, r, s)], 1.0) if (model, ft, r, s) in C else (None, None)
                    else:
                        m = times.get((model, ft), {}).get(r, {}).get(s)
                        ft_hours, tau = (m / 60, args.tau_hours) if m is not None else (None, None)

                    try:
                        res = kfb_score(pt[0][M], pt[1][M], target_ref, rb, rf,
                                        alpha=args.alpha, aggregate=args.aggregate, tol=args.tol,
                                        ft_hours=ft_hours, tau_hours=tau,
                                        n_bootstrap=args.n_bootstrap, seed=s)
                    except ValueError as e:
                        warn_once(f"{SHORT[model]} {ft}: {e} skipped")
                        continue
                    row = dict(metric=metric, model=model, ft_task=ft, rate=r, seed=s, target_ref=target_ref,
                               S_base=float(pt[0][M].mean()), S_ft=float(pt[1][M].mean()),
                               G=res.gain, R=res.retention, KFB=res.kfb, BFE=res.bfe, ci95=res.ci95,
                               others="+".join(rb))
                    for ev in others:
                        if ev in rb:
                            row[f"R_{ev}"] = res.retention_per_task[ev]
                            row[f"P_{ev}"] = res.positive_transfer_per_task[ev]
                            row[f"meanBWT_{ev}"] = res.mean_bwt_per_task[ev]
                            row[f"Sbase_{ev}"] = float(rb[ev].mean())
                            if metric == "codebleu":
                                for c, v in component_retention(rbc[ev], rfc[ev], args.tol).items():
                                    if c != "codebleu":
                                        row[f"R_{ev}_{c.replace('_match_score', '')}"] = v
                    rows.append(row)

    if not rows:
        sys.stdout.flush()
        for m in warn:
            print("[warn]", m, file=sys.stderr)
        print(f"[{metric}] no results", file=sys.stderr)
        return
    OUT.mkdir(exist_ok=True)
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))

    # per seed
    extra = sorted({k for x in rows for k in x if k.startswith(("R_", "P_", "meanBWT_", "Sbase_"))})
    cols = ["metric", "model", "ft_task", "rate", "seed", "target_ref", "S_base", "S_ft", "G", "R", "KFB", "BFE",
            "ci95_lo", "ci95_hi", "others"] + extra
    with (OUT / f"kfb_seed{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for x in rows:
            x = {**x, "ci95_lo": x["ci95"][0] if x["ci95"] else None, "ci95_hi": x["ci95"][1] if x["ci95"] else None}
            f.write(",".join(fmt(x.get(c)) for c in cols) + "\n")

    # mean over seeds
    agg = defaultdict(list)
    for x in rows:
        agg[(x["model"], x["ft_task"], x["rate"])].append(x)
    keys = sorted(agg, key=lambda k: (MODELS.index(k[0]), TASKS.index(k[1]), k[2]))
    mean = lambda xs, k: st.mean(x[k] for x in xs) if all(x.get(k) is not None for x in xs) else None
    sd = lambda xs, k: (st.stdev(x[k] for x in xs) if len(xs) > 1 else 0.0) \
        if all(x.get(k) is not None for x in xs) else None
    cols2 = ["G", "R", "KFB", "BFE"]
    with (OUT / f"kfb_score{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write("model,ft_task,rate,n_seed," + ",".join(f"{c}_mean,{c}_std" for c in cols2) + ","
                + ",".join(f"{c}_mean" for c in extra) + ",others,cost_source\n")
        for k in keys:
            xs = agg[k]
            vals = [fmt(v) for c in cols2 for v in (mean(xs, c), sd(xs, c))] + [fmt(mean(xs, c)) for c in extra]
            others = "/".join(sorted({x["others"] for x in xs}))
            src = csrc.get(k[:2], "-") if args.tau_hours is None else "measured"
            f.write(f"{k[0]},{k[1]},{k[2]},{len(xs)}," + ",".join(vals) + f",{others},{src}\n")

    # best data size per alpha and aggregate (tol as given)
    with (OUT / f"kfb_best{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write("alpha,aggregate,model,ft_task,best_rate_KFB,KFB,best_rate_BFE,BFE\n")
        best = {}
        for a in ALPHAS:
            for ag in AGGREGATES:
                by = defaultdict(list)
                for k in keys:
                    kv, bv = [], []
                    for x in agg[k]:
                        rs = [x[f"R_{ev}"] for ev in x["others"].split("+")]
                        kfb = weighted_harmonic(x["G"], min(rs) if ag == "min" else st.mean(rs), a)
                        kv.append(kfb)
                        if x["BFE"] is not None:
                            bv.append(kfb * x["BFE"] / x["KFB"] if x["KFB"] > 0 else 0.0)
                    by[k[:2]].append((st.mean(kv), st.mean(bv) if len(bv) == len(kv) else None, k[2]))
                for (model, ft), v in by.items():
                    kb = max(v, key=lambda t: t[0])
                    bb = max((t for t in v if t[1] is not None), key=lambda t: t[1], default=None)
                    best[(a, ag, model, ft)] = (kb[2], kb[0], bb[2] if bb else None, bb[1] if bb else None)
                    f.write(f"{a:g},{ag},{model},{ft},{kb[2]},{kb[0]:.4f},"
                            f"{bb[2] if bb else ''},{fmt(bb[1]) if bb else ''}\n")

    # summary
    print(f"metric={metric}  alpha={args.alpha}  aggregate={args.aggregate}  tol={args.tol}  "
          f"tau={'full-data FT time' if args.tau_hours is None else f'{args.tau_hours}h'}  strategy={args.strategy}")
    for k in keys:
        xs = agg[k]
        bfe = mean(xs, "BFE")
        print("  %-9s %-8s %2d%%  G=%.3f  R=%.3f  KFB=%.3f±%.3f  BFE=%s  (n=%d, R from %s)" % (
            SHORT[k[0]], k[1], k[2], mean(xs, "G"), mean(xs, "R"), mean(xs, "KFB"), sd(xs, "KFB"),
            "-" if bfe is None else f"{bfe:.3f}", len(xs), "/".join(sorted({x["others"] for x in xs}))))
    print("\nbest data size (max KFB / max BFE)")
    combos = [(a, ag) for a in ALPHAS for ag in AGGREGATES]
    print("  %-18s" % "" + "".join("%16s" % f"a={a:g},{ag}" for a, ag in combos))
    for m, t in sorted({k[:2] for k in keys}, key=lambda k: (MODELS.index(k[0]), TASKS.index(k[1]))):
        cells = []
        for a, ag in combos:
            b = best.get((a, ag, m, t))
            cells.append("%16s" % (f"{b[0]}% / {b[2]}%" if b and b[2] else f"{b[0]}% / -" if b else "-"))
        print("  %-18s" % f"{SHORT[m]} {t}" + "".join(cells))
    sys.stdout.flush()
    for m in warn:
        print("[warn]", m, file=sys.stderr)
    sys.stderr.flush()
    print(f"-> {OUT}/kfb_seed{sfx}.csv, kfb_score{sfx}.csv, kfb_best{sfx}.csv")


if __name__ == "__main__":
    main()
