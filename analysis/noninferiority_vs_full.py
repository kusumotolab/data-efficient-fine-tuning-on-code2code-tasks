#!/usr/bin/env python3
"""RQ1: non-inferiority of random r % FT to full-data FT on per-sample scores.

For every test example, the r % side is the mean over the five seeds, the reference is the
full-data FT model (random 100 %, seed 42).
  * non-inferiority : H0 mean(diff) <= -delta, one-sided one-sample t test (the lower test of TOST)
  * margin          : delta = 0.05 x mean score of the full-data FT model
  * Holm family     : the 6 rates of one (task, model, metric); reject when Holm p < 0.05
  * reported        : the lowest rate at which non-inferiority holds
For reference the CSV also carries the upper one-sided test, TOST (p = max of the two) and a
two-sided Wilcoxon signed-rank test (zero_method="pratt"), each Holm-corrected in the same family.
These columns are not used in the paper.

Input : results/{task}/{per-sample dir}/*.json
Output: outputs/noninferiority_5seed.csv
usage: python -m analysis.noninferiority_vs_full
"""
import sys

import numpy as np
from scipy.stats import ttest_1samp, wilcoxon

from common.config import (FULL_RATE, FULL_SEED, MODELS, OUTPUT_DIR as OUT, RATES, RESULTS_DIR as RESULTS,
                           SEEDS, TASK_NAME, result_name)
from common.metrics import METRICS as METRIC_DEFS
from common.results import holm, per_sample as load_per_sample

OUT.mkdir(parents=True, exist_ok=True)

TASKS = list(TASK_NAME.items())
ALPHA = 0.05
MARGIN = 0.05

# metric -> (per-sample directory, per-sample key). Exact Match is left out: its full-data
# mean is too small for a relative margin. A CSS sample that cannot be parsed scores 0
# (as in the corpus-level CSS). Scores are used on their raw scale (MI 0-100, CSS 0-10);
# the margin is relative, so the decisions do not depend on the scale.
METRICS = {m: (METRIC_DEFS[m].sample_dir, METRIC_DEFS[m].sample_key)
           for m in ["codebleu", "crystalbleu", "codebertscore", "syntax", "mi", "css"]}


def one_sided(diffs, delta):
    """(p_ni, p_ub): lower H0 mean <= -delta and upper H0 mean >= +delta, one-sided t tests."""
    if delta <= 0 or len(diffs) < 2:
        return 1.0, 1.0
    if np.all(diffs == diffs[0]):
        d = float(diffs[0])
        return (0.0 if d > -delta else 1.0), (0.0 if d < delta else 1.0)
    p_ni = float(ttest_1samp(diffs, -delta, alternative="greater").pvalue)
    p_ub = float(ttest_1samp(diffs, delta, alternative="less").pvalue)
    return p_ni, p_ub


rows = []
for task_dir, task in TASKS:
    for model in MODELS:
        for metric, (mdir, key) in METRICS.items():
            base_path = RESULTS / task_dir / mdir / result_name(model, "random", FULL_RATE, FULL_SEED)
            if not base_path.exists():
                print("[skip] no baseline: %s" % base_path, file=sys.stderr)
                continue
            base = load_per_sample(base_path, key)
            base_mean = float(np.mean(list(base.values())))
            delta = MARGIN * base_mean
            family = []
            for rate in RATES:
                per_seed = []
                for seed in SEEDS:
                    p = RESULTS / task_dir / mdir / result_name(model, "random", rate, seed)
                    if p.exists():
                        per_seed.append(load_per_sample(p, key))
                    else:
                        print("[warn] missing %s" % p.name, file=sys.stderr)
                if not per_seed:
                    continue
                ids = sorted(set(base) & set.intersection(*[set(d) for d in per_seed]))
                x = np.array([np.mean([d[i] for d in per_seed]) for i in ids])
                y = np.array([base[i] for i in ids])
                diffs = x - y
                p_ni, p_ub = one_sided(diffs, delta)
                p_two = 1.0 if np.all(diffs == 0) else float(
                    wilcoxon(x, y, zero_method="pratt", alternative="two-sided").pvalue)
                family.append(dict(task=task, model=model, metric=metric, rate=rate,
                                   n=len(ids), n_seed=len(per_seed), base_mean=base_mean,
                                   delta=delta, mean_diff=float(diffs.mean()),
                                   rel_diff_pct=float(diffs.mean()) / base_mean * 100,
                                   p_ni_raw=p_ni, p_ub_raw=p_ub,
                                   p_tost_raw=max(p_ni, p_ub), p_raw=p_two))
            if not family:
                continue
            for col, flag in (("p_ni", "noninferior"), ("p_tost", "equiv")):
                for r, p in zip(family, holm([r[col + "_raw"] for r in family])):
                    r[col + "_holm"] = p
                    r[flag] = p < ALPHA
            for r, p in zip(family, holm([r["p_raw"] for r in family])):
                r["p_holm"] = p
                r["verdict"] = ("n.s." if p >= ALPHA
                                else ("r%>full" if r["mean_diff"] > 0 else "r%<full"))
            rows.extend(family)
            print("[info] %s %s %s done" % (task, model, metric), file=sys.stderr)

fields = ["task", "model", "metric", "rate", "n", "n_seed", "base_mean", "delta", "mean_diff",
          "rel_diff_pct", "p_ni_raw", "p_ni_holm", "noninferior", "p_ub_raw",
          "p_tost_raw", "p_tost_holm", "equiv", "p_raw", "p_holm", "verdict"]
with (OUT / "noninferiority_5seed.csv").open("w", encoding="utf-8") as f:
    f.write(",".join(fields) + "\n")
    for r in rows:
        f.write(",".join(("%.6g" % r[k]) if isinstance(r[k], float) else str(r[k])
                         for k in fields) + "\n")

print("\n=== lowest non-inferior sampling rate (RQ1) ===")
for _, task in TASKS:
    for model in MODELS:
        cells = []
        for metric in METRICS:
            hit = next((r["rate"] for r in rows
                        if r["task"] == task and r["model"] == model
                        and r["metric"] == metric and r["noninferior"]), None)
            cells.append("%s=%s" % (metric, hit if hit else ">60"))
        print("%-12s %-30s %s" % (task, model, "  ".join(cells)))
print("\n-> %s/noninferiority_5seed.csv" % OUT, file=sys.stderr)
