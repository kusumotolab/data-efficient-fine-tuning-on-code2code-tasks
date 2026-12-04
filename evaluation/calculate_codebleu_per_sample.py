#!/usr/bin/env python3
"""Compute sentence-level (per-sample) CodeBLEU from saved predictions.

Reads  results/{dir}/codebleu_score/*.json   (not modified)
Writes results/{dir}/codebleu_sample_score/*.json

Each sample is scored by calling codebleu.calc_codebleu on that single
(reference, prediction) pair, with the same language and default settings
(weights 0.25 x 4, whitespace tokenizer, no smoothing) as
evaluation/calculate_codebleu.py.  Predictions are used as stored (no fence
stripping), so the corpus-level value in the input file and the per-sample
values come from exactly the same strings.

One change from calling the library as is: the library combines the terms as
0.25 * (dataflow_match_score or 1).  The "or 1" is meant for a reference
without data flow (the score is 0 because total_count == 0).  On a single
sample it also turns a real score of 0 (the reference has data flow but none
of it matched) into 1, which gives a failed output the full data-flow term.
We use 1 only when the reference has no data flow.

Run with PYTHONHASHSEED=0: dataflow_match depends on set/dict order, so its
value changes slightly (about +-0.0005 in corpus CodeBLEU) between processes
otherwise.

Output JSON:
  source               : input file name
  lang                 : CodeBLEU language
  codebleu_corpus      : the corpus-level block copied from the input file
  codebleu_sample_mean : mean of the per-sample codebleu values
  n_total              : number of samples
  n_no_dataflow        : number of samples whose reference has no data flow
  samples              : [{id, codebleu, ngram_match_score,
                           weighted_ngram_match_score, syntax_match_score,
                           dataflow_match_score, ref_dataflow_count}]

Usage (from the package root):
  PYTHONHASHSEED=0 python -m evaluation.calculate_codebleu_per_sample CRF CTrans refactor CTrans_ft-CRF [--jobs 10]
"""
import argparse
import json
import logging
from multiprocessing import Pool

from codebleu import calc_codebleu
from codebleu.dataflow_match import (dfg_function, get_data_flow, normalize_dataflow,
                                     remove_comments_and_docstrings)
from codebleu.utils import get_tree_sitter_language
from tree_sitter import Parser

from common.config import CODEBLEU_LANG, RESULTS_DIR, TASKS, result_dir_name

logging.disable(logging.WARNING)

# evaluation language per result directory; cross-task dirs "{eval}_ft-{ft}" use the
# language of the evaluated task {eval}
LANG = {result_dir_name(ev, ft): CODEBLEU_LANG[ev] for ev in TASKS for ft in TASKS}
KEYS = ("codebleu", "ngram_match_score", "weighted_ngram_match_score",
        "syntax_match_score", "dataflow_match_score")

_PARSERS = {}


def ref_dataflow_count(reference, lang):
    """Number of normalized data flows in the reference
    (same steps as codebleu.dataflow_match.corpus_dataflow_match)."""
    if lang not in _PARSERS:
        parser = Parser()
        parser.language = get_tree_sitter_language(lang)
        _PARSERS[lang] = [parser, dfg_function[lang]]
    reference = reference.strip()
    try:
        reference = remove_comments_and_docstrings(reference, lang)
    except Exception:
        pass
    return len(normalize_dataflow(get_data_flow(reference, _PARSERS[lang])))


def score_file(job):
    in_path, out_path, lang = job
    with open(in_path, encoding="utf-8") as f:
        payload = json.load(f)
    rows, n_no_df = [], 0
    for s in payload["samples"]:
        r = calc_codebleu([[s["reference"]]], [s["prediction"]], lang=lang)
        n_ref_df = ref_dataflow_count(s["reference"], lang)
        df_term = r["dataflow_match_score"] if n_ref_df > 0 else 1.0
        r["codebleu"] = 0.25 * (r["ngram_match_score"] + r["weighted_ngram_match_score"]
                                + r["syntax_match_score"] + df_term)
        if n_ref_df == 0:
            n_no_df += 1
        rows.append({"id": s["id"], **{k: round(float(r[k]), 6) for k in KEYS},
                     "ref_dataflow_count": n_ref_df})
    out = {
        "source": in_path.name,
        "lang": lang,
        "codebleu_corpus": payload.get("codebleu"),
        "codebleu_sample_mean": round(sum(x["codebleu"] for x in rows) / len(rows), 6),
        "n_total": len(rows),
        "n_no_dataflow": n_no_df,
        "samples": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    tmp.rename(out_path)
    return "%s/%s corpus=%s sample_mean=%.4f n=%d no_df=%d" % (
        out_path.parent.parent.name, in_path.name,
        (payload.get("codebleu") or {}).get("codebleu"), out["codebleu_sample_mean"],
        len(rows), n_no_df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+", choices=list(LANG))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (debug)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = RESULTS_DIR
    jobs = []
    for task in args.tasks:
        for p in sorted((root / task / "codebleu_score").glob("*.json")):
            q = root / task / "codebleu_sample_score" / p.name
            if q.exists() and not args.overwrite:
                continue
            jobs.append((p, q, LANG[task]))
    if args.limit:
        jobs = jobs[:args.limit]
    print("%d file(s) to score" % len(jobs), flush=True)
    with Pool(args.jobs) as pool:
        for i, msg in enumerate(pool.imap_unordered(score_file, jobs), 1):
            print("[%d/%d] %s" % (i, len(jobs), msg), flush=True)


if __name__ == "__main__":
    main()
