#!/usr/bin/env python3
"""Friedman tests per task x model (complement of corpus_scores_and_friedman.py, which pools
the models of a task into the blocks).

  H_M: treatments = 4 selection methods (k = 4), blocks = the 6 sampling rates (n = 6)
  H_R: treatments = 6 sampling rates (k = 6), blocks = the 4 selection methods (n = 4)
Holm family: the 9 cells (3 tasks x 3 models) of one (metric, hypothesis).

Input : outputs/corpus_scores.csv (analysis.corpus_scores_and_friedman)
Output: outputs/friedman_by_model.csv
usage: python -m analysis.friedman_by_model
"""
import csv

from scipy.stats import friedmanchisquare

from common.config import MODELS, OUTPUT_DIR as OUT, RATES, TASK_NAME
from common.results import holm

TASKS = list(TASK_NAME.values())
METHODS = ["random", "consistency", "complexity", "dual"]
METRICS = ["codebleu", "crystalbleu", "codebertscore", "syntax", "css", "mi"]


S = {}
with (OUT / "corpus_scores.csv").open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        S[(r["task"], r["model"], r["method"], int(r["rate"]), r["metric"])] = float(r["mean"])

res = {}
for metric in METRICS:
    for hyp in ["H_M", "H_R"]:
        for task in TASKS:
            for model in MODELS:
                if hyp == "H_M":          # treatments = methods (k=4), blocks = rates (n=6)
                    cols = [[S[(task, model, me, r, metric)] for r in RATES] for me in METHODS]
                    n, k = len(RATES), len(METHODS)
                else:                      # treatments = rates (k=6), blocks = methods (n=4)
                    cols = [[S[(task, model, me, r, metric)] for me in METHODS] for r in RATES]
                    n, k = len(METHODS), len(RATES)
                chi2, p = friedmanchisquare(*cols)
                res[(metric, hyp, task, model)] = dict(
                    chi2=float(chi2), p_raw=float(p),
                    W=float(chi2) / (n * (k - 1)), n=n, k=k)

for metric in METRICS:
    for hyp in ["H_M", "H_R"]:
        keys = [(metric, hyp, t, m) for t in TASKS for m in MODELS]
        for key, p in zip(keys, holm([res[k]["p_raw"] for k in keys])):
            res[key]["p_holm"] = p

with (OUT / "friedman_by_model.csv").open("w", encoding="utf-8") as f:
    f.write("task,model,hypothesis,metric,n,k,chi2,p_raw,p_holm,W\n")
    for task in TASKS:
        for model in MODELS:
            for hyp in ["H_M", "H_R"]:
                for metric in METRICS:
                    r = res[(metric, hyp, task, model)]
                    f.write("%s,%s,%s,%s,%d,%d,%.4f,%.6g,%.6g,%.4f\n"
                            % (task, model, hyp, metric, r["n"], r["k"],
                               r["chi2"], r["p_raw"], r["p_holm"], r["W"]))

# summary
gt = sum(1 for t in TASKS for m in MODELS for me in METRICS
         if res[(me, "H_R", t, m)]["W"] > res[(me, "H_M", t, m)]["W"])
print("W_R > W_M : %d/54" % gt)
for hyp in ["H_M", "H_R"]:
    sig = sum(1 for t in TASKS for m in MODELS for me in METRICS
              if res[(me, hyp, t, m)]["p_holm"] < 0.05)
    ws = [res[(me, hyp, t, m)]["W"] for t in TASKS for m in MODELS for me in METRICS]
    print("%s: rejected %2d/54  W range %.3f-%.3f" % (hyp, sig, min(ws), max(ws)))
print("-> %s/friedman_by_model.csv" % OUT)
