#!/usr/bin/env python3
"""CodeBERTScore (Zhou et al., EMNLP 2023) of the generated code against the reference.

Every token of prediction and reference is embedded with a CodeBERT encoder and the tokens
are matched greedily by cosine similarity (precision / recall / F1 / F3). The model is
``neulab/codebert-java`` from the ``code-bert-score`` package (downloaded on first use; GPU
used when available). There is no C# model, so the Java model is also used for code
translation. Empty predictions score 0.

Input : results/{dir}/codebleu_score/*.json
Output: results/{dir}/codebertscore/*.json (block "codebertscore" with mean P / R / F1 / F3,
        per-sample "codebertscore_f1")
usage : python -m evaluation.calculate_codebertscore {result_dir} [--batch-size 64]
"""
import argparse
import json
import sys

import code_bert_score

from common.config import RESULTS_DIR
from common.results import CODEBLEU_SAMPLE_KEYS, codebleu_files, extract_code, load_samples, write_metric_file


def process_file(input_path, output_path, args):
    with input_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    samples, key = load_samples(payload)
    if args.limit is not None:
        samples = samples[:args.limit]

    predictions, references, scored = [], [], []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        pred = extract_code(sample.get(args.field, ""), not args.no_strip_fences)
        ref = sample.get("reference", "")
        ref = ref if isinstance(ref, str) else ""
        for ck in CODEBLEU_SAMPLE_KEYS:
            sample.pop(ck, None)
        if pred.strip() and ref.strip():      # empty strings crash the encoder
            predictions.append(pred)
            references.append(ref)
            scored.append(sample)
        else:
            sample["codebertscore_f1"] = 0.0

    if predictions:
        kwargs = {"batch_size": args.batch_size}
        if args.model_type:
            kwargs["model_type"] = args.model_type
        else:
            kwargs["lang"] = args.lang
        P, R, F1, F3 = code_bert_score.score(cands=predictions, refs=references, **kwargs)
        for sample, f1 in zip(scored, F1.tolist()):
            sample["codebertscore_f1"] = round(float(f1), 4)
        mean = lambda t: round(float(t.mean()), 4)
        block = {"precision": mean(P), "recall": mean(R), "f1": mean(F1), "f3": mean(F3),
                 "n_scored": len(predictions), "n_total": len(samples)}
    else:
        block = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f3": 0.0, "n_scored": 0, "n_total": len(samples)}

    write_metric_file(output_path, payload, samples, key, "codebertscore", block, args.keep_text)
    print(f"  {input_path.name}: F1={block['f1']:.4f} (P={block['precision']:.4f}, R={block['recall']:.4f}, "
          f"F3={block['f3']:.4f}, n={block['n_scored']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir", help="directory under results/, e.g. CRF or CTrans_ft-CRF")
    ap.add_argument("--lang", default="java", help="neulab/codebert-{lang} (default: java, also for C#)")
    ap.add_argument("--model-type", default=None, help="explicit HuggingFace model id (overrides --lang)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--field", default="prediction", help="sample field to score (default: prediction)")
    ap.add_argument("--no-strip-fences", action="store_true", help="keep markdown code fences")
    ap.add_argument("--keep-text", action="store_true", help="also copy input/reference/prediction")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (debug)")
    args = ap.parse_args()

    files = codebleu_files(args.result_dir)
    if not files:
        sys.exit(f"no JSON files in results/{args.result_dir}/codebleu_score")
    out_dir = RESULTS_DIR / args.result_dir / "codebertscore"
    print(f"{len(files)} file(s) in results/{args.result_dir}")
    for p in files:
        process_file(p, out_dir / p.name, args)


if __name__ == "__main__":
    main()
