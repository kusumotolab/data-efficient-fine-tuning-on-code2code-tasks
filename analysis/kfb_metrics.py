#!/usr/bin/env python3
"""KFB under every evaluation metric, compared with the result under CodeBLEU.

Reads the outputs of kfb_analysis.py --metric m and kfb_nstar.py --metric m for every metric m
and reports per model x FT task
  n*        : argmax_n KFB_0.5(n) (mean over five seeds); near_opt = data sizes not
              distinguishable from n* given the seed variation
  KFB, G, R : values at n* (mean over five seeds)
  Sbase_min : smallest mean base score over the retention tasks; below NEAR_ZERO (0.01), R rests
              on the few samples the base model scores on and swings between 0 and 1, so
              R_reliable = 0 (happens for em and css)
  rho_cb    : Spearman correlation between the seed-mean KFB_0.5(n) curve (n = 10..60 %) and
              the CodeBLEU one
  same_nstar_cb    : 1 if n* equals the CodeBLEU n*
  nstar_in_cb_near : 1 if n* is in the CodeBLEU near_opt set
A model x task with undefined G (the full-data FT model does not beat the base model) has no row.

Input : outputs/kfb_seed{sfx}.csv, kfb_nstar{sfx}.csv, kfb_nstar_curve{sfx}.csv
        (sfx is "" for CodeBLEU and "_{metric}" otherwise)
Output: outputs/kfb_metrics.csv
usage : python -m analysis.kfb_metrics
"""
import csv
import statistics as st
from collections import defaultdict

from scipy.stats import spearmanr

from analysis.kfb_analysis import METRICS, NEAR_ZERO
from analysis.kfb_nstar import MODELS, OUT, TASKS, suffix

ALPHA = "0.5"


def read(name):
    p = OUT / name
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(metric):
    sfx = suffix(metric)
    seed, ns, curve = read(f"kfb_seed{sfx}.csv"), read(f"kfb_nstar{sfx}.csv"), read(f"kfb_nstar_curve{sfx}.csv")
    if seed is None or ns is None or curve is None:
        return None
    sbase = defaultdict(list)
    for x in seed:
        sbase[(x["model"], x["ft_task"])] += [float(x[f"Sbase_{ev}"]) for ev in x["others"].split("+")]
    out = {}
    for x in ns:
        if x["alpha"] != ALPHA:
            continue
        k = (x["model"], x["ft_task"])
        out[k] = dict(n_star=int(x["n_star"]), KFB=float(x["KFB_mean"]), KFB_std=float(x["KFB_std"]),
                      G=float(x["G_mean"]), R=float(x["R_mean"]), seed_agree=f'{x["n_seed_agree"]}/{x["n_seed"]}',
                      near=[int(n) for n in x["near_opt"].split("/")], Sbase_min=min(sbase[k]), others=None)
        out[k]["others"] = "+".join(sorted({y["others"] for y in seed if (y["model"], y["ft_task"]) == k}))
    for x in curve:
        k = (x["model"], x["ft_task"])
        if x["alpha"] == ALPHA and k in out:
            out[k].setdefault("curve", {})[int(x["rate"])] = float(x["KFB_mean"])
    return out


def main():
    data = {m: load(m) for m in METRICS}
    missing = [m for m, d in data.items() if d is None]
    if missing:
        raise SystemExit(f"run kfb_analysis.py / kfb_nstar.py first for: {', '.join(missing)}")
    cb = data["codebleu"]

    rows = []
    for metric, d in data.items():
        for k in sorted(d, key=lambda k: (MODELS.index(k[0]), TASKS.index(k[1]))):
            x = d[k]
            rho = same = near = None
            if k in cb:
                rates = sorted(set(x["curve"]) & set(cb[k]["curve"]))
                a, b = [x["curve"][n] for n in rates], [cb[k]["curve"][n] for n in rates]
                rho = spearmanr(a, b)[0] if len(set(a)) > 1 and len(set(b)) > 1 else float("nan")
                same = int(x["n_star"] == cb[k]["n_star"])
                near = int(x["n_star"] in cb[k]["near"])
            rows.append(dict(metric=metric, model=k[0], ft_task=k[1], n_star=x["n_star"], KFB=x["KFB"],
                             KFB_std=x["KFB_std"], G=x["G"], R=x["R"], n_seed_agree=x["seed_agree"],
                             near_opt="/".join(map(str, x["near"])), Sbase_min=x["Sbase_min"],
                             R_reliable=int(x["Sbase_min"] >= NEAR_ZERO), rho_cb=rho, same_nstar_cb=same,
                             nstar_in_cb_near=near, others=x["others"]))

    cols = list(rows[0])
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    with (OUT / "kfb_metrics.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(fmt(r[c]) for c in cols) + "\n")

    # summary
    keys = [(m, t) for m in MODELS for t in TASKS]
    print(f"n* = argmax_n KFB_{ALPHA}(n) (%). CL/DS/QW = CodeLlama/DeepSeek/Qwen. * = R rests on a few samples "
          f"(mean base score on a retention task < {NEAR_ZERO}), - = G undefined")
    ab = {"codellama-7b-instruct-hf": "CL", "deepseek-coder-6.7b-instruct": "DS", "qwen2.5-coder-7b-instruct": "QW"}
    print("  %-14s" % "metric" + "".join("%13s" % f"{ab[m]}-{t}" for m, t in keys))
    for metric, d in data.items():
        cells = []
        for k in keys:
            x = d.get(k)
            cells.append("%13s" % ("-" if x is None else f'{x["n_star"]}{"" if x["Sbase_min"] >= NEAR_ZERO else "*"}'))
        print("  %-14s" % metric + "".join(cells))
    print("\nagreement with CodeBLEU (over model x task)")
    print("  %-14s %8s %10s %14s %10s" % ("metric", "n_cells", "same n*", "in CB near_opt", "median rho"))
    for metric in METRICS:
        if metric == "codebleu":
            continue
        rs = [r for r in rows if r["metric"] == metric and r["same_nstar_cb"] is not None]
        rhos = [r["rho_cb"] for r in rs if r["rho_cb"] == r["rho_cb"]]
        print("  %-14s %8d %10s %14s %10s" % (
            metric, len(rs), f'{sum(r["same_nstar_cb"] for r in rs)}/{len(rs)}',
            f'{sum(r["nstar_in_cb_near"] for r in rs)}/{len(rs)}', f"{st.median(rhos):+.2f}" if rhos else "-"))
    print(f"-> {OUT}/kfb_metrics.csv")


if __name__ == "__main__":
    main()
