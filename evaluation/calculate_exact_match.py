#!/usr/bin/env python3
"""Exact Match (EM) of the generated code against the reference.

  exact_match     : equality after fence stripping and whitespace normalisation (every run of
                    whitespace collapsed to one space), as CodeXGLUE reports EM on its
                    pre-tokenised data
  exact_match_raw : string equality after fence stripping only

Input : results/{dir}/codebleu_score/*.json
Output: results/{dir}/exact_match_score/*.json (block "exact_match", per-sample "exact_match")
usage : python -m evaluation.calculate_exact_match {result_dir}
"""
import argparse
import json
import sys

from common.config import RESULTS_DIR
from common.results import CODEBLEU_SAMPLE_KEYS, codebleu_files, extract_code, load_samples, write_metric_file


def normalise(code: str) -> str:
    return " ".join(code.split())


def process_file(input_path, output_path, args):
    with input_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    samples, key = load_samples(payload)
    if args.limit is not None:
        samples = samples[:args.limit]

    n_match = n_match_raw = n_total = 0
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        pred = extract_code(sample.get(args.field, ""), not args.no_strip_fences)
        ref = sample.get("reference", "")
        ref = ref if isinstance(ref, str) else ""
        for ck in CODEBLEU_SAMPLE_KEYS:
            sample.pop(ck, None)
        match = bool(ref.strip()) and normalise(pred) == normalise(ref)
        match_raw = bool(ref.strip()) and pred.strip() == ref.strip()
        sample["exact_match"] = match
        n_total += 1
        n_match += match
        n_match_raw += match_raw

    block = {"exact_match": round(n_match / n_total, 4) if n_total else 0.0,
             "exact_match_raw": round(n_match_raw / n_total, 4) if n_total else 0.0,
             "n_match": n_match, "n_total": n_total}
    write_metric_file(output_path, payload, samples, key, "exact_match", block, args.keep_text)
    print(f"  {input_path.name}: EM={block['exact_match']:.4f} ({n_match}/{n_total}, "
          f"raw={block['exact_match_raw']:.4f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir", help="directory under results/, e.g. CRF or CTrans_ft-CRF")
    ap.add_argument("--field", default="prediction", help="sample field to score (default: prediction)")
    ap.add_argument("--no-strip-fences", action="store_true", help="keep markdown code fences")
    ap.add_argument("--keep-text", action="store_true", help="also copy input/reference/prediction")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (debug)")
    args = ap.parse_args()

    files = codebleu_files(args.result_dir)
    if not files:
        sys.exit(f"no JSON files in results/{args.result_dir}/codebleu_score")
    out_dir = RESULTS_DIR / args.result_dir / "exact_match_score"
    print(f"{len(files)} file(s) in results/{args.result_dir}")
    for p in files:
        process_file(p, out_dir / p.name, args)


if __name__ == "__main__":
    main()
