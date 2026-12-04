#!/usr/bin/env python3
"""Statistical tests for forgetting: does fine-tuning on bug fixing (CRF) lower the score on
code translation (CTrans)?

Compared models
  * 0% FT model      : results/CTrans/{dir}/{model}_base.json
  * bug-fixing FT    : results/CTrans_ft-CRF/{dir}/{model}_lora_random_{rate}_seed{seed}.json
                       (rates 10..60, five seeds)

Analysis 1 (per rate, per-sample paired, fixed margin delta = 0.05 on the raw scale)
  d_i = (mean over five seeds of the bug-fixing FT score on sample i) - (0% FT score on i)
  * non-inferiority : H0 mean(d) <= -delta  vs  H1 mean(d) > -delta   (one-sample t, greater)
  * test for loss   : H0 mean(d) >= -delta  vs  H1 mean(d) < -delta   (one-sample t, less)
  Holm correction over the six rates within each (model, metric), separately per test.

Analysis 2 (trend over rates)
  Jonckheere-Terpstra test, two-sided. Groups = six rates (ordered), five observations
  per group = corpus-level score of each seed. p-value by Monte Carlo permutation
  (N_PERM permutations, fixed RNG seed). Holm over the 12 tests (3 models x 4 metrics).

Metrics: CodeBLEU (per-sample: codebleu_sample_score; corpus: codebleu_score),
CrystalBLEU, CodeBERTScore (F1), SyntaxValid.

Output: outputs/rq2_noninferiority.csv, outputs/rq2_jt.csv
usage : python -m analysis.crosstask_forgetting_tests   (a few minutes: 2.4 M JT permutations)
"""
import json

import numpy as np
from scipy.stats import ttest_1samp

from common.config import MODELS, OUTPUT_DIR as OUT, RATES, RESULTS_DIR as RES, SEEDS
from common.results import holm
DELTA = 0.05
ALPHA = 0.05
N_PERM = 200000
RNG_SEED = 0

# metric -> (per-sample dir, per-sample key, corpus dir, corpus block, corpus field)
METRICS = {
    "codebleu":      ("codebleu_sample_score", "codebleu", "codebleu_score", "codebleu", "codebleu"),
    "crystalbleu":   ("crystalbleu_score", "crystalbleu", "crystalbleu_score", "crystalbleu", "crystalbleu"),
    "codebertscore": ("codebertscore", "codebertscore_f1", "codebertscore", "codebertscore", "f1"),
    "syntax":        ("syntax_valid_score", "syntax_valid", "syntax_valid_score", "syntax_valid",
                      "syntax_valid_rate"),
}


def per_sample(path, key):
    with open(path, encoding="utf-8") as f:
        return {s["id"]: float(s[key]) for s in json.load(f)["samples"] if key in s}


def corpus(path, block, field):
    with open(path, encoding="utf-8") as f:
        return float(json.load(f)[block][field])


def jt_stat(groups):
    """Jonckheere-Terpstra statistic: sum over ordered group pairs (i<j) of
    #(x in g_i, y in g_j, x < y) + 0.5 * #(x == y)."""
    s = 0.0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a = np.asarray(groups[i])[:, None]
            b = np.asarray(groups[j])[None, :]
            s += float((a < b).sum()) + 0.5 * float((a == b).sum())
    return s


def jt_test(groups, rng):
    sizes = [len(g) for g in groups]
    pooled = np.concatenate([np.asarray(g, float) for g in groups])
    obs = jt_stat(groups)
    n = len(pooled)
    mean = (n * n - sum(k * k for k in sizes)) / 4.0
    cuts = np.cumsum(sizes)[:-1]
    count = 0
    for _ in range(N_PERM):
        perm = rng.permutation(pooled)
        stat = jt_stat(np.split(perm, cuts))
        if abs(stat - mean) >= abs(obs - mean) - 1e-12:
            count += 1
    p = (count + 1) / (N_PERM + 1)
    return obs, mean, p


def main():
    rows1 = []
    for model in MODELS:
        for metric, (sdir, skey, cdir, cblock, cfield) in METRICS.items():
            base = per_sample(RES / "CTrans" / sdir / f"{model}_base.json", skey)
            fam = []
            for rate in RATES:
                seeds = [per_sample(RES / "CTrans_ft-CRF" / sdir /
                                    f"{model}_lora_random_{rate}_seed{s}.json", skey) for s in SEEDS]
                ids = sorted(set(base).intersection(*[set(x) for x in seeds]))
                ft = np.array([np.mean([x[i] for x in seeds]) for i in ids])
                b = np.array([base[i] for i in ids])
                d = ft - b
                p_ni = float(ttest_1samp(d, -DELTA, alternative="greater").pvalue)
                p_loss = float(ttest_1samp(d, -DELTA, alternative="less").pvalue)
                fam.append(dict(model=model, metric=metric, rate=rate, n=len(ids),
                                base_mean=float(b.mean()), ft_mean=float(ft.mean()),
                                mean_diff=float(d.mean()), p_noninf_raw=p_ni, p_loss_raw=p_loss))
            for r, p in zip(fam, holm([r["p_noninf_raw"] for r in fam])):
                r["p_noninf_holm"] = p
                r["noninferior"] = p < ALPHA
            for r, p in zip(fam, holm([r["p_loss_raw"] for r in fam])):
                r["p_loss_holm"] = p
                r["loss"] = p < ALPHA
            rows1.extend(fam)

    f1 = ["model", "metric", "rate", "n", "base_mean", "ft_mean", "mean_diff",
          "p_noninf_raw", "p_noninf_holm", "noninferior", "p_loss_raw", "p_loss_holm", "loss"]
    with open(OUT / "rq2_noninferiority.csv", "w", encoding="utf-8") as f:
        f.write(",".join(f1) + "\n")
        for r in rows1:
            f.write(",".join("%.6g" % r[k] if isinstance(r[k], float) else str(r[k]) for k in f1) + "\n")

    rng = np.random.default_rng(RNG_SEED)
    rows2 = []
    for model in MODELS:
        for metric, (sdir, skey, cdir, cblock, cfield) in METRICS.items():
            groups = [[corpus(RES / "CTrans_ft-CRF" / cdir /
                              f"{model}_lora_random_{rate}_seed{s}.json", cblock, cfield)
                       for s in SEEDS] for rate in RATES]
            obs, mean, p = jt_test(groups, rng)
            rows2.append(dict(model=model, metric=metric, jt=obs, jt_null_mean=mean,
                              direction="increasing" if obs > mean else "decreasing",
                              mean_10=float(np.mean(groups[0])), mean_60=float(np.mean(groups[-1])),
                              p_raw=p))
    for r, p in zip(rows2, holm([r["p_raw"] for r in rows2])):
        r["p_holm"] = p
        r["significant"] = p < ALPHA
    f2 = ["model", "metric", "jt", "jt_null_mean", "direction", "mean_10", "mean_60",
          "p_raw", "p_holm", "significant"]
    with open(OUT / "rq2_jt.csv", "w", encoding="utf-8") as f:
        f.write(",".join(f2) + "\n")
        for r in rows2:
            f.write(",".join("%.6g" % r[k] if isinstance(r[k], float) else str(r[k]) for k in f2) + "\n")

    print("== Analysis 1 (delta = %.2f) ==" % DELTA)
    for r in rows1:
        print("%-10s %-13s %2d%%  diff %+.4f  noninf %s (p=%.3g)  loss %s (p=%.3g)" % (
            r["model"][:10], r["metric"], r["rate"], r["mean_diff"], r["noninferior"],
            r["p_noninf_holm"], r["loss"], r["p_loss_holm"]))
    print("== Analysis 2 (Jonckheere-Terpstra, two-sided, %d permutations) ==" % N_PERM)
    for r in rows2:
        print("%-10s %-13s %s  10%%=%.4f 60%%=%.4f  p=%.4g  holm=%.4g  %s" % (
            r["model"][:10], r["metric"], r["direction"], r["mean_10"], r["mean_60"],
            r["p_raw"], r["p_holm"], r["significant"]))


if __name__ == "__main__":
    main()
