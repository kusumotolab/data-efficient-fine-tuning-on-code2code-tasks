#!/usr/bin/env python3
"""CrystalBLEU (Eghbali & Pradel, ASE 2022) of the generated code against the reference.

BLEU computed while ignoring the k most frequent ("trivially shared") 1..4-grams, so that
boilerplate shared by any two snippets (``;``, ``)``, ``public`` ...) does not inflate the
score. The trivially shared n-grams (top k = 500) are taken from the references of the test
set (the references of the first input file; they are identical across files), or from
--corpus-file. Tokenisation: identifiers / numbers / two-character operators / single
symbols (equivalent to whitespace splitting on the pre-tokenised CodeXGLUE data).

Input : results/{dir}/codebleu_score/*.json
Output: results/{dir}/crystalbleu_score/*.json (corpus block "crystalbleu",
        per-sample sentence-level "crystalbleu" with smoothing method1)
usage : python -m evaluation.calculate_crystalbleu {result_dir} [--k 500]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from crystalbleu import corpus_bleu
from nltk.translate.bleu_score import SmoothingFunction
from nltk.util import ngrams

from common.config import RESULTS_DIR
from common.results import CODEBLEU_SAMPLE_KEYS, codebleu_files, extract_code, load_samples, write_metric_file

TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*"        # identifiers / keywords
    r"|\d+(?:\.\d+)?"                # numbers
    r"|==|!=|<=|>=|&&|\|\||\+\+|--|->|=>|::|\?\?|<<|>>"  # two-char operators
    r"|\S"                           # any other single symbol
)
MAX_N = 4


def tokenize(code: str) -> list:
    return TOKEN_RE.findall(code)


def trivially_shared_ngrams(corpus_tokens, k: int) -> dict:
    frequencies = Counter()
    for tokens in corpus_tokens:
        for n in range(1, MAX_N + 1):
            frequencies.update(ngrams(tokens, n))
    return dict(frequencies.most_common(k))


def build_shared_ngrams(files, args):
    if args.corpus_file:
        with Path(args.corpus_file).open(encoding="utf-8") as fh:
            corpus = [tokenize(line.strip()) for line in fh if line.strip()]
        source = args.corpus_file
    else:
        with files[0].open(encoding="utf-8") as fh:
            samples, _ = load_samples(json.load(fh))
        corpus = [tokenize(s.get("reference", "")) for s in samples if isinstance(s, dict)]
        source = f"{files[0].name} (references)"
    print(f"trivially shared n-grams: top {args.k} from {source} ({len(corpus)} snippets)")
    return trivially_shared_ngrams(corpus, args.k)


def process_file(input_path, output_path, shared, args):
    with input_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    samples, key = load_samples(payload)
    if args.limit is not None:
        samples = samples[:args.limit]

    references, hypotheses = [], []
    smoother = SmoothingFunction().method1
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        pred = extract_code(sample.get(args.field, ""), not args.no_strip_fences)
        ref = sample.get("reference", "")
        ref = ref if isinstance(ref, str) else ""
        for ck in CODEBLEU_SAMPLE_KEYS:
            sample.pop(ck, None)
        ref_tokens, pred_tokens = tokenize(ref), tokenize(pred)
        references.append([ref_tokens])
        hypotheses.append(pred_tokens)
        sentence = (corpus_bleu([[ref_tokens]], [pred_tokens], ignoring=shared, smoothing_function=smoother)
                    if pred_tokens and ref_tokens else 0.0)
        sample["crystalbleu"] = round(float(sentence), 4)

    corpus_score = corpus_bleu(references, hypotheses, ignoring=shared) if hypotheses else 0.0
    block = {"crystalbleu": round(float(corpus_score), 4), "k": args.k, "n_total": len(hypotheses)}
    write_metric_file(output_path, payload, samples, key, "crystalbleu", block, args.keep_text)
    print(f"  {input_path.name}: CrystalBLEU={block['crystalbleu']:.4f} (n={block['n_total']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir", help="directory under results/, e.g. CRF or CTrans_ft-CRF")
    ap.add_argument("--k", type=int, default=500, help="number of trivially shared n-grams (default: 500)")
    ap.add_argument("--corpus-file", default=None,
                    help="corpus for the shared n-grams, one snippet per line (default: test references)")
    ap.add_argument("--field", default="prediction", help="sample field to score (default: prediction)")
    ap.add_argument("--no-strip-fences", action="store_true", help="keep markdown code fences")
    ap.add_argument("--keep-text", action="store_true", help="also copy input/reference/prediction")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (debug)")
    args = ap.parse_args()

    files = codebleu_files(args.result_dir)
    if not files:
        sys.exit(f"no JSON files in results/{args.result_dir}/codebleu_score")
    out_dir = RESULTS_DIR / args.result_dir / "crystalbleu_score"
    print(f"{len(files)} file(s) in results/{args.result_dir}")
    shared = build_shared_ngrams(files, args)
    for p in files:
        process_file(p, out_dir / p.name, shared, args)


if __name__ == "__main__":
    main()
