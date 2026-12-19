#!/usr/bin/env python3
"""Cross-task non-inferiority and inferiority tests against the 0% FT model (all task pairs).

For every pair "FT task -> evaluation task", model and metric, each random m% FT model
(m = 10..60) is compared with the 0% FT model on the test split of the evaluation task.

Compared models
  * 0% FT model : results/{eval}/{sample_dir}/{model}_base.json
  * m% FT model : results/{eval}_ft-{ft}/{sample_dir}/{model}_lora_random_{rate}_seed{seed}.json

Per rate (per-sample paired, relative margin)
  d_i   = (mean over five seeds of the m% FT score on sample i) - (0% FT score on i)
  delta = 5 % of the mean per-sample score of the 0% FT model
  * non-inferiority : H0 mean(d) <= -delta  vs  H1 mean(d) > -delta   (one-sample t, greater)
  * inferiority     : H0 mean(d) >= -delta  vs  H1 mean(d) < -delta   (one-sample t, less)
  The two tests are the two one-sided tests of TOST. Holm correction over the six rates
  within each (FT task, evaluation task, model, metric), separately per test; alpha = 0.05.

Per combination
  max_rate      : the highest rate that is non-inferior
  inferior_all  : inferior at all six rates
  none          : non-inferior at no rate, and not inferior at all six rates

Metrics: CodeBLEU (per-sample), CrystalBLEU, CodeBERTScore (F1), SyntaxValid, MI (/100).
CSS is not used: the 0% FT outputs can almost never be parsed, so it scores ~0.

Output: outputs/rq2_inferiority.csv (per condition), outputs/rq2_inferiority_summary.csv
usage : python -m analysis.crosstask_inferiority
"""
import numpy as np
from scipy.stats import ttest_1samp

from common.config import (MODELS, OUTPUT_DIR as OUT, RATES, RESULTS_DIR as RES, SEEDS,
                           TASK_NAME, TASKS, base_name, result_dir_name, result_name)
from common.metrics import METRICS as ALL_METRICS
from common.results import holm, per_sample

MARGIN = 0.05
ALPHA = 0.05
METRICS = [ALL_METRICS[m] for m in ("codebleu", "crystalbleu", "codebertscore", "syntax", "mi")]


def p_one_sided(diffs, delta, alternative):
    """alternative="greater": non-inferiority; alternative="less": inferiority."""
    if len(diffs) < 2:
        return 1.0
    if np.all(diffs == diffs[0]):
        d = float(diffs[0])
        hit = d > -delta if alternative == "greater" else d < -delta
        return 0.0 if hit else 1.0
    return float(ttest_1samp(diffs, -delta, alternative=alternative).pvalue)


def scaled(path, metric):
    return {k: v / metric.scale for k, v in per_sample(path, metric.sample_key).items()}


def main():
    rows, summary = [], []
    for ft in TASKS:
        for ev in TASKS:
            if ev == ft:
                continue
            cross = result_dir_name(ev, ft)
            for model in MODELS:
                for m in METRICS:
                    base_path = RES / ev / m.sample_dir / base_name(model)
                    if not base_path.exists():
                        print(f"[skip] no 0% FT model: {base_path}")
                        continue
                    base = scaled(base_path, m)
                    family = []
                    for rate in RATES:
                        per_seed = []
                        for seed in SEEDS:
                            p = RES / cross / m.sample_dir / result_name(model, "random", rate, seed)
                            if p.exists():
                                per_seed.append(scaled(p, m))
                            else:
                                print(f"[warn] missing {p}")
                        if not per_seed:
                            continue
                        ids = sorted(set(base).intersection(*[set(d) for d in per_seed]))
                        x = np.array([np.mean([d[i] for d in per_seed]) for i in ids])
                        y = np.array([base[i] for i in ids])
                        diffs = x - y
                        delta = MARGIN * float(y.mean())
                        family.append(dict(ft_task=TASK_NAME[ft], eval_task=TASK_NAME[ev],
                                           model=model, metric=m.name, rate=rate, n=len(ids),
                                           n_seed=len(per_seed), base_mean=float(y.mean()),
                                           ft_mean=float(x.mean()), delta=delta,
                                           mean_diff=float(diffs.mean()),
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
                    if ok:
                        category, max_rate = "max_rate", max(ok)
                    elif len(bad) == len(RATES):
                        category, max_rate = "inferior_all", ""
                    else:
                        category, max_rate = "none", ""
                    summary.append(dict(ft_task=TASK_NAME[ft], eval_task=TASK_NAME[ev],
                                        model=model, metric=m.name, category=category,
                                        max_rate=max_rate,
                                        noninferior_rates=" ".join(map(str, ok)),
                                        inferior_rates=" ".join(map(str, bad))))

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["ft_task", "eval_task", "model", "metric", "rate", "n", "n_seed", "base_mean",
              "ft_mean", "delta", "mean_diff", "p_ni_raw", "p_ni_holm", "noninferior",
              "p_inf_raw", "p_inf_holm", "inferior"]
    with (OUT / "rq2_inferiority.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(fields) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k])
                             for k in fields) + "\n")
    sfields = ["ft_task", "eval_task", "model", "metric", "category", "max_rate",
               "noninferior_rates", "inferior_rates"]
    with (OUT / "rq2_inferiority_summary.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(sfields) + "\n")
        for s in summary:
            f.write(",".join(str(s[k]) for k in sfields) + "\n")

    print(f"conditions: {len(rows)}, non-inferior: {sum(r['noninferior'] for r in rows)}, "
          f"inferior: {sum(r['inferior'] for r in rows)}, "
          f"neither: {sum(not r['noninferior'] and not r['inferior'] for r in rows)}")
    for cat in ("max_rate", "inferior_all", "none"):
        print(f"{cat:<13} {sum(s['category'] == cat for s in summary)}")
    print(f"-> {OUT}/rq2_inferiority.csv, rq2_inferiority_summary.csv")


if __name__ == "__main__":
    main()
