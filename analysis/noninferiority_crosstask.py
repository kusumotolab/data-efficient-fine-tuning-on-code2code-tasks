#!/usr/bin/env python3
"""RQ2: non-inferiority of random r % FT to the 0 % FT model on the other tasks.

Counterpart of analysis.noninferiority_vs_full (RQ1). RQ1 compares with the full-data FT model
on the FT task and reports the lowest non-inferior rate. RQ2 evaluates every FT task on the two
other tasks, compares with the 0 % FT model (the base model without fine-tuning) and reports the
highest non-inferior rate.

  * task pairs      : FT task -> evaluation task, all 6 directions x 3 models x 5 metrics
                      (CodeBLEU, CrystalBLEU, CodeBERTScore, SyntaxValid, MI). CSS is left out:
                      almost every output of the 0 % FT models cannot be parsed and scores 0.
  * difference      : diff_i = (mean over five seeds of the r % FT score on test sample i)
                      - (0 % FT score on i), from results/{eval}_ft-{ft}/ and results/{eval}/*_base.json
  * non-inferiority : H0 mean(diff) <= -delta, one-sided one-sample t test (as in RQ1)
  * inferiority     : H0 mean(diff) >= -delta (H1: more than delta lower), the other one-sided
                      test of TOST with the same delta. Used only to describe the combinations in
                      which non-inferiority is not shown at any rate.
  * margin          : delta = MARGIN x mean per-sample score of the 0 % FT model;
                      MARGIN = 0.01 in the paper (--margin 0.05: sensitivity check)
  * Holm family     : the 6 rates of one (FT task, evaluation task, model, metric), separately
                      for the two tests; reject when Holm p < 0.05
  * MI is divided by 100 (mean_diff on the [0, 1] scale; delta is relative, so no decision changes)

Output (outputs/, or outputs/margin{N}/ when --margin is not 0.01)
  noninferiority_rq2_5seed.csv     per condition (FT task, evaluation task, model, metric, rate)
  noninferiority_rq2_max_rate.csv  highest non-inferior rate per combination ("none": no rate);
                                   gaps lists lower rates at which non-inferiority fails
  inferiority_rq2_5seed.csv        per condition, both one-sided tests
  inferiority_rq2_summary.csv      per combination: max_rate / inferior_all (inferior at all six
                                   rates) / none (neither)
usage: python -m analysis.noninferiority_crosstask [--margin 0.01]
"""
import argparse
import sys

import numpy as np
from scipy.stats import ttest_1samp

from common.config import MODELS, OUTPUT_DIR, RATES, RESULTS_DIR as RESULTS, SEEDS, TASK_NAME, result_name
from common.metrics import METRICS as METRIC_DEFS
from common.results import holm, per_sample

TASKS = list(TASK_NAME.items())
ALPHA = 0.05
PAPER_MARGIN = 0.01

# metric -> (per-sample directory, per-sample key, scale)
METRICS = {m: (METRIC_DEFS[m].sample_dir, METRIC_DEFS[m].sample_key, METRIC_DEFS[m].scale)
           for m in ["codebleu", "crystalbleu", "codebertscore", "syntax", "mi"]}


def load(path, key, scale):
    return {i: v / scale for i, v in per_sample(path, key).items()}


def p_one_sided(diffs, delta, alternative):
    """alternative="greater": H0 mean(diff) <= -delta (non-inferiority).
    alternative="less"   : H0 mean(diff) >= -delta (inferiority)."""
    if len(diffs) < 2:
        return 1.0
    if np.all(diffs == diffs[0]):
        d = float(diffs[0])
        hit = d > -delta if alternative == "greater" else d < -delta
        return 0.0 if hit else 1.0
    return float(ttest_1samp(diffs, -delta, alternative=alternative).pvalue)


def fmt(v):
    return ("%.6g" % v) if isinstance(v, float) else str(v)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for r in rows:
            f.write(",".join(fmt(r[k]) for k in fields) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--margin", type=float, default=PAPER_MARGIN,
                    help="relative margin (fraction of the 0%% FT mean); default %(default)s")
    args = ap.parse_args()
    margin = args.margin
    out = OUTPUT_DIR if margin == PAPER_MARGIN else OUTPUT_DIR / ("margin%g" % (margin * 100))
    out.mkdir(parents=True, exist_ok=True)

    rows, ni_summary, inf_summary = [], [], []
    for ft_dir, ft in TASKS:
        for ev_dir, ev in TASKS:
            if ev_dir == ft_dir:
                continue
            cross = RESULTS / ("%s_ft-%s" % (ev_dir, ft_dir))
            for model in MODELS:
                for metric, (mdir, key, scale) in METRICS.items():
                    base_path = RESULTS / ev_dir / mdir / ("%s_base.json" % model)
                    if not base_path.exists():
                        print("[skip] no 0%% FT model: %s" % base_path, file=sys.stderr)
                        continue
                    base = load(base_path, key, scale)
                    family = []
                    for rate in RATES:
                        per_seed = []
                        for seed in SEEDS:
                            p = cross / mdir / result_name(model, "random", rate, seed)
                            if p.exists():
                                per_seed.append(load(p, key, scale))
                            else:
                                print("[warn] missing %s" % p, file=sys.stderr)
                        if not per_seed:
                            continue
                        ids = sorted(set(base) & set.intersection(*[set(d) for d in per_seed]))
                        x = np.array([np.mean([d[i] for d in per_seed]) for i in ids])
                        y = np.array([base[i] for i in ids])
                        diffs = x - y
                        base_mean = float(y.mean())
                        delta = margin * base_mean
                        family.append(dict(ft_task=ft, eval_task=ev, model=model, metric=metric,
                                           rate=rate, n=len(ids), n_seed=len(per_seed),
                                           base_mean=base_mean, ft_mean=float(x.mean()),
                                           delta=delta, mean_diff=float(diffs.mean()),
                                           rel_pct=float(x.mean()) / base_mean * 100
                                           if base_mean > 0 else float("nan"),
                                           p_ni_raw=p_one_sided(diffs, delta, "greater"),
                                           p_inf_raw=p_one_sided(diffs, delta, "less")))
                    if not family:
                        continue
                    p_ni = holm([r["p_ni_raw"] for r in family])
                    p_inf = holm([r["p_inf_raw"] for r in family])
                    for r, a, b in zip(family, p_ni, p_inf):
                        r["p_ni_holm"], r["p_inf_holm"] = a, b
                        r["noninferior"], r["inferior"] = a < ALPHA, b < ALPHA
                    rows.extend(family)

                    ok = [r["rate"] for r in family if r["noninferior"]]
                    bad = [r["rate"] for r in family if r["inferior"]]
                    max_rate = max(ok) if ok else None
                    gaps = [r["rate"] for r in family
                            if max_rate is not None and r["rate"] < max_rate and not r["noninferior"]]
                    ni_summary.append(dict(ft_task=ft, eval_task=ev, model=model, metric=metric,
                                           max_rate=max_rate if max_rate else "none",
                                           gaps=" ".join(map(str, gaps)), n_noninferior=len(ok)))
                    if ok:
                        category = "max_rate"
                    elif len(bad) == len(RATES):
                        category = "inferior_all"
                    else:
                        category = "none"
                    inf_summary.append(dict(ft_task=ft, eval_task=ev, model=model, metric=metric,
                                            category=category,
                                            max_rate=max_rate if max_rate else "",
                                            noninferior_rates=" ".join(map(str, ok)),
                                            inferior_rates=" ".join(map(str, bad))))

    write_csv(out / "noninferiority_rq2_5seed.csv",
              ["ft_task", "eval_task", "model", "metric", "rate", "n", "n_seed", "base_mean",
               "ft_mean", "delta", "mean_diff", "rel_pct", "p_ni_raw", "p_ni_holm", "noninferior"],
              rows)
    write_csv(out / "noninferiority_rq2_max_rate.csv",
              ["ft_task", "eval_task", "model", "metric", "max_rate", "gaps", "n_noninferior"],
              ni_summary)
    write_csv(out / "inferiority_rq2_5seed.csv",
              ["ft_task", "eval_task", "model", "metric", "rate", "n", "n_seed", "base_mean",
               "ft_mean", "delta", "mean_diff", "p_ni_raw", "p_ni_holm", "noninferior",
               "p_inf_raw", "p_inf_holm", "inferior"],
              rows)
    write_csv(out / "inferiority_rq2_summary.csv",
              ["ft_task", "eval_task", "model", "metric", "category", "max_rate",
               "noninferior_rates", "inferior_rates"],
              inf_summary)

    print("=== highest non-inferior sampling rate (RQ2, margin %g%%; none: no rate) ===" % (margin * 100))
    for s in ni_summary:
        print("%-12s -> %-12s %-30s %-13s %s%s" % (
            s["ft_task"], s["eval_task"], s["model"], s["metric"], s["max_rate"],
            " (gaps: %s)" % s["gaps"] if s["gaps"] else ""))
    n60 = sum(s["max_rate"] == RATES[-1] for s in ni_summary)
    print("\nnon-inferior at %d%%: %d / %d combinations" % (RATES[-1], n60, len(ni_summary)))
    print("conditions: %d, non-inferior: %d, inferior: %d, neither: %d"
          % (len(rows), sum(r["noninferior"] for r in rows), sum(r["inferior"] for r in rows),
             sum(not r["noninferior"] and not r["inferior"] for r in rows)))
    for cat in ("max_rate", "inferior_all", "none"):
        print("%-13s %d" % (cat, sum(s["category"] == cat for s in inf_summary)))
    print("-> %s/{noninferiority,inferiority}_rq2_*.csv" % out, file=sys.stderr)


if __name__ == "__main__":
    main()
