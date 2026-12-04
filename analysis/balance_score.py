#!/usr/bin/env python3
"""FT Balance Score (FBS): what is gained, lost and spent when the data size changes, in one value.

When model m is fine-tuned on task t with r % of the data (seed s), three axes in [0, 1]:
  A (acquisition): share of the full-data FT improvement on the target task that is obtained
                   A = (S_t(r) - S_t(base)) / (S_t(full) - S_t(base))
  R (retention)  : share of the zero-shot performance kept on the other tasks (mean over tasks)
                   R = mean_o  S_o^{ft=t}(r) / S_o(base)
  C (cost)       : fine-tuning time relative to full-data FT, C = T(r) / T(full) (analysis.ft_cost)
The ideal point is A = 1, R = 1, C = 0; FBS is one minus the weighted RMS distance from it
  FBS = 1 - sqrt( (w_A (1-A')^2 + w_R (1-R')^2 + w_C C^2) / (w_A + w_R + w_C) )
where A', R' are clipped to [0, 1] (gains beyond full-data FT or on other tasks earn nothing extra).

Notes
  - S is the corpus-level score of --metric (default CodeBLEU); A and R are computed per seed
    and then averaged.
  - Cross-task results whose prompt differs from the zero-shot baseline (refactoring evaluated
    with the per-sample instruction) are not used for R (a warning is printed).
  - The best data size is also reported for other weightings (cost lighter / heavier ...).

Output: outputs/balance_score{_metric}.csv  (A, R, C, FBS per model, ft_task, rate)
        outputs/balance_best{_metric}.csv   (data size with the highest FBS per weighting)
usage : python -m analysis.balance_score [--metric codebleu] [--weights 1 1 1]
"""
import argparse
import statistics as st
import sys
from collections import defaultdict

from analysis.ft_cost import cost_table, load_times
from common.config import (FULL_SEED, MODELS, MODEL_SHORT, OUTPUT_DIR as OUT, RATES, RESULTS_DIR as RESULTS,
                           SEEDS, TASKS)
from common.metrics import METRICS as METRIC_DEFS
from common.results import corpus_value, prompt_version

METRICS = ["codebleu", "crystalbleu", "codebertscore", "syntax", "em"]
# weights (w_A, w_R, w_C) of the sensitivity analysis
WEIGHT_SETS = {
    "equal":       (1, 1, 1),
    "no_cost":     (1, 1, 0),
    "cost_light":  (1, 1, 0.5),
    "cost_heavy":  (1, 1, 2),
    "gain_heavy":  (2, 1, 1),
    "retain_heavy": (1, 2, 1),
}


def cross_pairs():
    """FT task -> evaluation tasks with cross-task results (results/{eval}_ft-{ft}/ exists)."""
    out = defaultdict(list)
    for ft in TASKS:
        for ev in TASKS:
            if ev != ft and (RESULTS / f"{ev}_ft-{ft}").is_dir():
                out[ft].append(ev)
    return out


def score(task_dir, metric, name):
    return corpus_value(task_dir, metric, name)


def fbs(a, r, c, w):
    wa, wr, wc = w
    a, r = min(max(a, 0.0), 1.0), min(max(r, 0.0), 1.0)
    return 1 - ((wa * (1 - a) ** 2 + wr * (1 - r) ** 2 + wc * c ** 2) / (wa + wr + wc)) ** 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metric", default="codebleu", choices=METRICS)
    ap.add_argument("--weights", nargs=3, type=float, default=[1, 1, 1], metavar=("W_A", "W_R", "W_C"))
    args = ap.parse_args()
    metric, w = args.metric, tuple(args.weights)
    sfx = "" if metric == "codebleu" else f"_{metric}"

    pairs = cross_pairs()
    C, csrc = cost_table(load_times())
    warn = []

    rows = []  # per seed
    for model in MODELS:
        for ft in TASKS:
            base_t = score(ft, metric, f"{model}_base.json")
            full_t = score(ft, metric, f"{model}_lora_random_100_seed{FULL_SEED}.json")
            if base_t is None or full_t is None:
                warn.append(f"{model} {ft}: no base/full-data result, skipped"); continue
            others = []
            for ev in pairs[ft]:
                b = score(ev, metric, f"{model}_base.json")
                if b is None:
                    continue
                others.append((ev, b))
            for r in RATES:
                for s in SEEDS:
                    name = f"{model}_lora_random_{r}_seed{s}.json"
                    st_r = score(ft, metric, name)
                    if st_r is None or (model, ft, r, s) not in C:
                        continue
                    ret = []
                    for ev, b in others:
                        cross_dir = f"{ev}_ft-{ft}"
                        p = RESULTS / cross_dir / METRIC_DEFS[metric].dir / name
                        if not p.exists():
                            continue
                        if ev == "refactor":
                            bv = prompt_version(RESULTS / ev / "codebleu_score" / f"{model}_base.json")
                            cv = prompt_version(RESULTS / cross_dir / "codebleu_score" / name)
                            if bv != cv:
                                msg = f"{model} {cross_dir}: prompt differs from the base model (base={bv}, cross={cv}); excluded from R"
                                if msg not in warn:
                                    warn.append(msg)
                                continue
                        ret.append(score(cross_dir, metric, name) / b)
                    if not ret:
                        continue
                    a = (st_r - base_t) / (full_t - base_t)
                    rows.append(dict(model=model, ft_task=ft, rate=r, seed=s, A=a, R=st.mean(ret),
                                     C=C[(model, ft, r, s)], n_other=len(ret),
                                     others="+".join(ev for ev, _ in others)))

    # aggregate over seeds
    agg = defaultdict(list)
    for x in rows:
        agg[(x["model"], x["ft_task"], x["rate"])].append(x)
    OUT.mkdir(exist_ok=True)
    table = []
    with (OUT / f"balance_score{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write("model,ft_task,rate,n_seed,A_mean,A_std,R_mean,R_std,C_mean,FBS_mean,FBS_std,others_used,cost_source\n")
        for (model, ft, r), xs in sorted(agg.items(), key=lambda kv: (MODELS.index(kv[0][0]), TASKS.index(kv[0][1]), kv[0][2])):
            fb = [fbs(x["A"], x["R"], x["C"], w) for x in xs]
            sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
            A, R, Cc = [x["A"] for x in xs], [x["R"] for x in xs], [x["C"] for x in xs]
            used = sorted({x["others"] for x in xs})[0]
            if any(x["n_other"] < len(x["others"].split("+")) for x in xs):
                used += "(partly excluded)"
            table.append((model, ft, r, xs))
            f.write("%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%s\n" % (
                model, ft, r, len(xs), st.mean(A), sd(A), st.mean(R), sd(R), st.mean(Cc),
                st.mean(fb), sd(fb), used, csrc.get((model, ft), "-")))

    # best data size per weighting
    with (OUT / f"balance_best{sfx}.csv").open("w", encoding="utf-8") as f:
        f.write("weights,w_A,w_R,w_C,model,ft_task,best_rate,FBS\n")
        best = {}
        for wname, ws in {"given": w, **WEIGHT_SETS}.items():
            by = defaultdict(list)
            for model, ft, r, xs in table:
                by[(model, ft)].append((st.mean(fbs(x["A"], x["R"], x["C"], ws) for x in xs), r))
            for (model, ft), v in by.items():
                val, r = max(v)
                best[(wname, model, ft)] = (r, val)
                f.write("%s,%g,%g,%g,%s,%s,%d,%.4f\n" % (wname, *ws, model, ft, r, val))

    # summary
    short = MODEL_SHORT
    print(f"metric={metric}  weights(w_A,w_R,w_C)={w}")
    for model, ft, r, xs in table:
        print("  %-9s %-8s %2d%%  A=%.3f  R=%.3f  C=%.3f  FBS=%.3f" % (
            short[model], ft, r, st.mean(x["A"] for x in xs), st.mean(x["R"] for x in xs),
            st.mean(x["C"] for x in xs), st.mean(fbs(x["A"], x["R"], x["C"], w) for x in xs)))
    print("\nbest data size per weighting")
    keys = sorted({(m, t) for _, m, t in best}, key=lambda k: (MODELS.index(k[0]), TASKS.index(k[1])))
    names = ["given", *WEIGHT_SETS]
    print("  %-18s" % "" + "".join("%13s" % n for n in names))
    for m, t in keys:
        print("  %-18s" % f"{short[m]} {t}" + "".join("%7d%% %.2f" % best[(n, m, t)] if (n, m, t) in best else "%13s" % "-" for n in names))
    for k, v in sorted(csrc.items()):
        if v != "measured":
            print(f"[info] FT time of {short[k[0]]} {k[1]}: {v}")
    for m in warn:
        print("[warn]", m, file=sys.stderr)
    print(f"-> {OUT}/balance_score{sfx}.csv, balance_best{sfx}.csv")


if __name__ == "__main__":
    main()
