#!/usr/bin/env python3
"""Equivalence of random r % FT and full-data FT (TOST) on per-sample scores.

For every test example, the r % side is the mean over the five seeds, the reference is the
full-data FT model (random 100 %, seed 42).
  * TOST       : two one-sided one-sample t tests on the differences, p = max(p1, p2)
  * difference : Wilcoxon signed-rank test (two-sided, zero_method="pratt")
  * equivalence margin delta = 0.05 x mean score of the full-data FT model
  * Holm family: the 6 rates of one (task, model, metric)

Input : results/{task}/{per-sample dir}/*.json (per-sample CodeBLEU from codebleu_sample_score)
Output: outputs/tost_5seed.csv
usage: python -m analysis.tost_vs_full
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

# metric -> (per-sample directory, per-sample key). A CSS sample that cannot be parsed
# scores 0 (as in the corpus-level CSS).
METRICS = {m: (METRIC_DEFS[m].sample_dir, METRIC_DEFS[m].sample_key)
           for m in ["codebleu", "crystalbleu", "codebertscore", "syntax", "mi", "css"]}


def tost(diffs, delta):
    """TOST: is the mean difference within +-delta? (max p of two one-sided t tests)"""
    if delta <= 0 or len(diffs) < 2:
        return 1.0
    if np.all(diffs == diffs[0]):
        return 0.0 if abs(float(diffs[0])) < delta else 1.0
    p1 = float(ttest_1samp(diffs, -delta, alternative="greater").pvalue)
    p2 = float(ttest_1samp(diffs, delta, alternative="less").pvalue)
    return max(p1, p2)


rows = []
for task_dir, task in TASKS:
    for model in MODELS:
        for metric, (mdir, key) in METRICS.items():
            base_path = RESULTS / task_dir / mdir / result_name(model, "random", FULL_RATE, FULL_SEED)
            if not base_path.exists():
                print("[skip] no baseline: %s" % base_path, file=sys.stderr)
                continue
            base = load_per_sample(base_path, key)
            delta = MARGIN * float(np.mean(list(base.values())))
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
                mean_diff = float(diffs.mean())
                tost_p = tost(diffs, delta)
                if np.all(diffs == 0):
                    p_two = 1.0
                else:
                    p_two = float(wilcoxon(x, y, zero_method="pratt",
                                           alternative="two-sided").pvalue)
                family.append(dict(task=task, model=model, metric=metric, rate=rate,
                                   n=len(ids), n_seed=len(per_seed), delta=delta,
                                   mean_diff=mean_diff, tost_p_raw=tost_p, p_raw=p_two))
            if not family:
                continue
            for r, p in zip(family, holm([r["tost_p_raw"] for r in family])):
                r["tost_p_holm"] = p
                r["equiv"] = p < ALPHA
            for r, p in zip(family, holm([r["p_raw"] for r in family])):
                r["p_holm"] = p
                r["verdict"] = ("n.s." if p >= ALPHA
                                else ("r%>full" if r["mean_diff"] > 0 else "r%<full"))
            rows.extend(family)
            print("[info] %s %s %s done" % (task, model, metric), file=sys.stderr)

fields = ["task", "model", "metric", "rate", "n", "n_seed", "delta", "mean_diff",
          "tost_p_raw", "tost_p_holm", "equiv", "p_raw", "p_holm", "verdict"]
with (OUT / "tost_5seed.csv").open("w", encoding="utf-8") as f:
    f.write(",".join(fields) + "\n")
    for r in rows:
        f.write(",".join(("%.6g" % r[k]) if isinstance(r[k], float) else str(r[k])
                         for k in fields) + "\n")

# smallest sampling rate that is equivalent
print("\n=== smallest equivalent sampling rate ===")
for _, task in TASKS:
    for model in MODELS:
        cells = []
        for metric in METRICS:
            hit = next((r["rate"] for r in rows
                        if r["task"] == task and r["model"] == model
                        and r["metric"] == metric and r["equiv"]), None)
            cells.append("%s=%s" % (metric, hit if hit else ">60"))
        print("%-12s %-30s %s" % (task, model, "  ".join(cells)))
print("\n-> %s/tost_5seed.csv" % OUT, file=sys.stderr)
