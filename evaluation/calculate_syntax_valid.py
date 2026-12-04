#!/usr/bin/env python3
"""Syntactic validity (SyntaxValid): share of outputs that parse without any syntax error.

A sample is valid when tree-sitter parses the prediction without any ERROR / MISSING node.
The datasets contain single methods, not compilation units, so a snippet that fails as is
is parsed once more wrapped in a dummy class (``class Wrapper { ... }``); it is valid if
either parse succeeds. Empty predictions are invalid. A surrounding markdown fence is removed.

    syntax_valid_rate = n_valid / n_total

Language: C# for code translation (result dirs starting with CTrans), Java otherwise.
Input : results/{dir}/codebleu_score/*.json
Output: results/{dir}/syntax_valid_score/*.json (block "syntax_valid", per-sample "syntax_valid")
usage : python -m evaluation.calculate_syntax_valid {result_dir}   e.g. CRF, CTrans_ft-CRF
"""
import argparse
import json
import sys

from common.config import RESULTS_DIR
from common.results import CODEBLEU_SAMPLE_KEYS, codebleu_files, extract_code, load_samples, write_metric_file
from common.treesitter import get_parser, language_of


def has_syntax_error(root) -> bool:
    """True if the parse tree contains any ERROR or MISSING node."""
    if root.has_error:
        return True
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            return True
        stack.extend(node.children)
    return False


def is_syntactically_valid(code: str, parser) -> bool:
    if not code or not code.strip():
        return False
    if not has_syntax_error(parser.parse(code.encode("utf-8")).root_node):
        return True
    wrapped = f"class Wrapper {{\n{code}\n}}"
    return not has_syntax_error(parser.parse(wrapped.encode("utf-8")).root_node)


def process_file(input_path, output_path, parser, args):
    with input_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    samples, key = load_samples(payload)
    if args.limit is not None:
        samples = samples[:args.limit]

    n_valid = n_empty = n_total = 0
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        code = extract_code(sample.get(args.field, ""), not args.no_strip_fences)
        for ck in CODEBLEU_SAMPLE_KEYS:
            sample.pop(ck, None)
        if not code or not code.strip():
            n_empty += 1
            valid = False
        else:
            valid = is_syntactically_valid(code, parser)
        sample["syntax_valid"] = valid
        n_total += 1
        n_valid += valid

    rate = round(n_valid / n_total, 4) if n_total else 0.0
    block = {"syntax_valid_rate": rate, "syntax_error_rate": round(1.0 - rate, 4) if n_total else 0.0,
             "n_valid": n_valid, "n_empty": n_empty, "n_total": n_total}
    write_metric_file(output_path, payload, samples, key, "syntax_valid", block, args.keep_text)
    print(f"  {input_path.name}: valid_rate={rate:.4f} (valid={n_valid}/{n_total}, empty={n_empty})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir", help="directory under results/, e.g. CRF or CTrans_ft-CRF")
    ap.add_argument("--field", default="prediction", help="sample field to score (default: prediction)")
    ap.add_argument("--no-strip-fences", action="store_true", help="keep markdown code fences")
    ap.add_argument("--keep-text", action="store_true", help="also copy input/reference/prediction")
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (debug)")
    args = ap.parse_args()

    language = language_of(args.result_dir)
    try:
        parser = get_parser(language)
    except ImportError as exc:
        sys.exit(f"tree-sitter grammar missing ({exc})")
    files = codebleu_files(args.result_dir)
    if not files:
        sys.exit(f"no JSON files in results/{args.result_dir}/codebleu_score")
    out_dir = RESULTS_DIR / args.result_dir / "syntax_valid_score"
    print(f"{len(files)} file(s) in results/{args.result_dir} [{language}]")
    for p in files:
        process_file(p, out_dir / p.name, parser, args)


if __name__ == "__main__":
    main()
