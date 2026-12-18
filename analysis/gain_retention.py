#!/usr/bin/env python3
"""RQ3: gain on the FT task, retention on the other two tasks, and Pareto-optimal sampling rates.

S_r(D) is the mean score of the r % FT model over the test samples of dataset D, averaged over
the five seeds (random selection); 0 % is the zero-shot model, 100 % full-data FT (seed 42).
  G = (S_r(D_FT) - S_0(D_FT)) / (S_100(D_FT) - S_0(D_FT)); undefined if S_100(D_FT) <= S_0(D_FT)
  R = mean over the two other datasets D of min(S_0(D), S_r(D)) / S_0(D);
      undefined if S_0(D) < 0.01 on either of them
G is not clipped. For each FT task x model x metric with both G and R defined, a rate is
Pareto-optimal if no other rate is at least as high in both G and R and higher in one of them
(G and R rounded to three decimals, as in the table).

R compares mean scores. It differs from the retention in kfb_analysis.py, which sums the drops of
the individual samples and leaves out refactoring results with a different prompt.
Metrics: CodeBLEU, CrystalBLEU, CodeBERTScore, SyntaxValid, MI (CSS is not used, as in RQ2).

Input : results/{task}/{per-sample dir}/*.json and results/{eval}_ft-{ft}/{per-sample dir}/*.json
Output (outputs/)
  gain_retention.csv        ft_task, model, metric, rate, S_0, S_r, S_100, G, R, R_{task}, pareto
                            (empty = undefined; pareto is empty unless G and R are both defined)
  gain_retention_table.tex  rows of the gain and retention table (10 % and 60 %; bold = Pareto-optimal)
  pareto_count.csv          rate, n_pareto, n_only (the only Pareto-optimal rate), n_combinations
  gain_retention_stats.txt  the numbers given in the text of RQ3
usage: python -m analysis.gain_retention [--jobs 8]
"""
import argparse
import statistics as st
from multiprocessing import Pool

from common.config import MODELS, OUTPUT_DIR as OUT, RATES, SEEDS, TASKS, base_name, full_name, result_name
from common.results import sample_mean

METRICS = ["codebleu", "crystalbleu", "codebertscore", "syntax", "mi"]
NEAR_ZERO = {"mi": 1.0}   # 0.01 on the [0, 1] scale; MI is stored on 0-100
DATASET = {"CRF": "BF", "CTrans": "CT", "refactor": "JR"}
MODEL = dict(zip(MODELS, ("CL", "DS", "QW")))
LOW, HIGH = RATES[0], RATES[-1]


def load(job):
    v = sample_mean(*job)
    if v is None:
        raise FileNotFoundError("missing result: %s %s %s" % job)
    return job, v


def load_all(jobs):
    """{(result dir, metric, file name): mean per-sample score}."""
    todo = []
    for metric in METRICS:
        for model in MODELS:
            runs = [result_name(model, "random", r, s) for r in RATES for s in SEEDS]
            for ft in TASKS:
                todo += [(ft, metric, n) for n in [base_name(model), full_name(model)] + runs]
                todo += [(f"{ev}_ft-{ft}", metric, n) for ev in TASKS if ev != ft for n in runs]
    with Pool(jobs) as pool:
        loaded = dict(pool.imap_unordered(load, todo, chunksize=4))
    for task in TASKS:    # every model must be averaged over the same test set
        sizes = {n for (d, _, _), (n, _) in loaded.items() if d.split("_ft-")[0] == task}
        if len(sizes) != 1:
            raise ValueError(f"{task}: different numbers of test samples {sorted(sizes)}")
    return {j: mean for j, (_, mean) in loaded.items()}


def pareto(points):
    """{rate: (G, R)} -> set of Pareto-optimal rates."""
    def dominated(a):
        return any(b != a and b[0] >= a[0] and b[1] >= a[1] for b in points.values())
    return {r for r, p in points.items() if not dominated(p)}


def combination(S, ft, model, metric):
    """One row per sampling rate for an FT task, a model and a metric."""
    def mean_r(result_dir, rate):
        return st.fmean(S[(result_dir, metric, result_name(model, "random", rate, s))] for s in SEEDS)
    s0, s100 = S[(ft, metric, base_name(model))], S[(ft, metric, full_name(model))]
    base = {ev: S[(ev, metric, base_name(model))] for ev in TASKS if ev != ft}
    r_defined = min(base.values()) >= NEAR_ZERO.get(metric, 0.01)
    rows = []
    for rate in RATES:
        sr = mean_r(ft, rate)
        kept = {ev: min(b, mean_r(f"{ev}_ft-{ft}", rate)) / b if b > 0 else None for ev, b in base.items()}
        rows.append(dict(ft_task=ft, model=model, metric=metric, rate=rate, S_0=s0, S_r=sr, S_100=s100,
                         G=(sr - s0) / (s100 - s0) if s100 > s0 else None,
                         R=st.fmean(kept.values()) if r_defined else None,
                         **{f"R_{t}": kept.get(t) for t in TASKS}, pareto=None))
    if s100 > s0 and r_defined:
        best = pareto({x["rate"]: (round(x["G"], 3), round(x["R"], 3)) for x in rows})
        for x in rows:
            x["pareto"] = int(x["rate"] in best)
    return rows


def table(combos):
    """Rows of the LaTeX table (gain block, then retention block)."""
    def cell(x, key):
        if x[key] is None:
            return r"\textit{u.d.}"
        return (r"\textbf{%.3f}" if x["pareto"] else "%.3f") % x[key]
    lines = []
    for key, title in (("G", "Gain on the FT task"), ("R", "Retention on the two evaluation tasks")):
        lines.append("%% %s: FT dataset, model, then 10%% and 60%% for %s" % (title, ", ".join(METRICS)))
        for ft in TASKS:
            for model in MODELS:
                cells = [cell(x, key) for m in METRICS for x in combos[(ft, model, m)]
                         if x["rate"] in (LOW, HIGH)]
                lines.append(" & ".join([DATASET[ft], MODEL[model]] + cells) + r" \\")
    return "\n".join(lines) + "\n"


def stats(combos):
    """Numbers given in the text of RQ3."""
    at = lambda xs, rate: next(x for x in xs if x["rate"] == rate)
    both = [xs for xs in combos.values() if xs[0]["pareto"] is not None]
    ret = [xs for xs in combos.values() if xs[0]["R"] is not None]
    high = [xs for xs in both if at(xs, HIGH)["pareto"]]
    change = [abs(at(xs, HIGH)["R"] - at(xs, LOW)["R"]) for xs in ret]
    full = lambda x: round(x["R"], 3) == 1
    return "\n".join([
        "combinations: %d; G and R defined: %d; R defined: %d" % (len(combos), len(both), len(ret)),
        "median G at %d%%: %.3f" % (LOW, st.median(at(xs, LOW)["G"] for xs in both)),
        "R = 1.000 at all rates: %d of %d" % (sum(all(map(full, xs)) for xs in ret), len(ret)),
        "|R(%d%%) - R(%d%%)| <= 0.05: %d of %d" % (HIGH, LOW, sum(c <= 0.05 for c in change), len(ret)),
        "combinations with several Pareto-optimal rates: %d" % sum(sum(x["pareto"] for x in xs) > 1 for xs in both),
        "%d%% Pareto-optimal: %d" % (HIGH, len(high)),
        "  median increase in G from %d%% to %d%%: %.3f"
        % (LOW, HIGH, st.median(at(xs, HIGH)["G"] - at(xs, LOW)["G"] for xs in high)),
        "  R = 1.000 at both rates: %d" % sum(full(at(xs, LOW)) and full(at(xs, HIGH)) for xs in high),
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=8, help="processes that read the result files")
    S = load_all(ap.parse_args().jobs)
    combos = {(ft, model, metric): combination(S, ft, model, metric)
              for ft in TASKS for model in MODELS for metric in METRICS}

    OUT.mkdir(parents=True, exist_ok=True)
    rows = [x for xs in combos.values() for x in xs]
    fmt = lambda v: "" if v is None else "%.6f" % v if isinstance(v, float) else str(v)
    with (OUT / "gain_retention.csv").open("w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(map(fmt, x.values())) + "\n")

    defined = [xs for xs in combos.values() if xs[0]["pareto"] is not None]
    with (OUT / "pareto_count.csv").open("w", encoding="utf-8") as f:
        f.write("rate,n_pareto,n_only,n_combinations\n")
        for i, rate in enumerate(RATES):
            f.write("%d,%d,%d,%d\n" % (
                rate, sum(xs[i]["pareto"] for xs in defined),
                sum(xs[i]["pareto"] and sum(x["pareto"] for x in xs) == 1 for xs in defined), len(defined)))

    (OUT / "gain_retention_table.tex").write_text(table(combos), encoding="utf-8")
    text = stats(combos)
    (OUT / "gain_retention_stats.txt").write_text(text, encoding="utf-8")
    print(text + (OUT / "pareto_count.csv").read_text(encoding="utf-8"))
    print(f"-> {OUT}/gain_retention.csv, gain_retention_table.tex, pareto_count.csv, gain_retention_stats.txt")


if __name__ == "__main__":
    main()
