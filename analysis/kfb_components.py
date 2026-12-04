#!/usr/bin/env python3
"""Acquisition and forgetting as separate values per metric (KFB without the harmonic mean).

Reads the per-seed output of kfb_analysis.py --metric all and reports, per model x FT task x
data size n (10..60 %), the mean and SD over the five seeds. Definitions as in kfb_score.py /
kfb_analysis.py.
  S_base, S_ft : mean per-sample score on the target task (base / after FT); S_ref is full-data FT (seed 42)
  G_raw        : (S_ft - S_base) / (S_ref - S_base) (not clipped; > 1 means better than full-data FT)
  G            : G_raw clipped to [0, 1] (the value used by KFB)
  F            : forgetting, mean over retention tasks j of F_j = sum_i max(0, s_i(base) - s_i(ft)) / sum_i s_i(base)
  R            : retention = 1 - F (mean of R_j)
  R_min        : the smallest R_j (worst retention task)
  R_{j}, P_{j}, meanBWT_{j}, Sbase_{j} : retention, positive transfer, difference of means and
                 mean base score per retention task j
  R_reliable   : 1 if the mean base score is >= 0.01 on every retention task; 0 means R rests
                 on a handful of samples (em, css)
The per-component retention of CodeBLEU (R_{j}_ngram ...) is in kfb_score.csv, not here.

Input : outputs/kfb_seed{sfx}.csv (sfx is "" for CodeBLEU and "_{metric}" otherwise)
Output: outputs/kfb_components.csv (all metrics stacked)
usage : python -m analysis.kfb_components
"""
import csv
import statistics as st
from collections import defaultdict

from analysis.kfb_analysis import METRICS, NEAR_ZERO
from analysis.kfb_nstar import MODELS, OUT, SHORT, TASKS, suffix

STATS = ["S_base", "S_ft", "target_ref", "G_raw", "G", "F", "R", "R_min"]
PER_TASK = ["R", "P", "meanBWT", "Sbase"]


def load(metric):
    """(model, ft, rate) -> [row dict per seed] (floats, with G_raw, F and R_min added)."""
    p = OUT / f"kfb_seed{suffix(metric)}.csv"
    if not p.exists():
        raise SystemExit(f"{p} not found: run analysis.kfb_analysis --metric {metric} first")
    d = defaultdict(list)
    with p.open(encoding="utf-8") as f:
        for x in csv.DictReader(f):
            y = {k: float(v) for k, v in x.items()
                 if v != "" and k not in ("metric", "model", "ft_task", "rate", "seed", "others")}
            y["seed"] = int(x["seed"])
            y["others"] = x["others"].split("+")
            y["G_raw"] = (y["S_ft"] - y["S_base"]) / (y["target_ref"] - y["S_base"])
            y["F"] = 1.0 - y["R"]
            y["R_min"] = min(y[f"R_{ev}"] for ev in y["others"])
            d[(x["model"], x["ft_task"], int(x["rate"]))].append(y)
    return d


def main():
    cols = (["metric", "model", "ft_task", "rate", "n_seed"]
            + [f"{c}_{s}" for c in STATS for s in ("mean", "std")]
            + [f"{c}_{t}" for t in TASKS for c in PER_TASK] + ["R_reliable", "others"])
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    rows = []
    for metric in METRICS:
        d = load(metric)
        for k in sorted(d, key=lambda k: (MODELS.index(k[0]), TASKS.index(k[1]), k[2])):
            xs = d[k]
            row = dict(metric=metric, model=k[0], ft_task=k[1], rate=k[2], n_seed=len(xs))
            for c in STATS:
                v = [x[c] for x in xs]
                row[f"{c}_mean"], row[f"{c}_std"] = st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)
            others = xs[0]["others"]
            for t in TASKS:
                for c in PER_TASK:
                    row[f"{c}_{t}"] = st.mean(x[f"{c}_{t}"] for x in xs) if t in others else None
            row["R_reliable"] = int(all(row[f"Sbase_{t}"] >= NEAR_ZERO for t in others))
            row["others"] = "+".join(others)
            rows.append(row)

    with (OUT / "kfb_components.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(fmt(r[c]) for c in cols) + "\n")

    # summary: G and R side by side (mean over seeds)
    for metric in METRICS:
        rs = [r for r in rows if r["metric"] == metric]
        print(f"[{metric}]  G (acquisition, unclipped G_raw) / R (retention); * = R rests on a few samples")
        print("  %-18s" % "" + "".join("%17s" % f"{n}%" for n in (10, 20, 30, 40, 50, 60)))
        for m in MODELS:
            for t in TASKS:
                cells = {r["rate"]: r for r in rs if r["model"] == m and r["ft_task"] == t}
                if not cells:
                    print("  %-18s  (G undefined)" % f"{SHORT[m]} {t}")
                    continue
                star = "" if next(iter(cells.values()))["R_reliable"] else "*"
                print("  %-18s" % f"{SHORT[m]} {t}{star}" + "".join(
                    "%17s" % (f'{c["G_raw_mean"]:.3f} / {c["R_mean"]:.3f}' if (c := cells.get(n)) else "-")
                    for n in (10, 20, 30, 40, 50, 60)))
        print()
    print(f"-> {OUT}/kfb_components.csv")


if __name__ == "__main__":
    main()
