#!/usr/bin/env python3
"""SyntaxValid of the dataset itself: the same validity check applied to the inputs and references.

Separates whether a low SyntaxValid (e.g. for refactoring) comes from the models or from the
dataset. Uses the same function as evaluation/calculate_syntax_valid.py.

Input : results/{task}/codebleu_score/*.json (input / reference of the test set)
Output: outputs/why_dataset_syntax.txt
usage : python -m analysis.check_ref_syntax
"""
import json

from common.config import FULL_RATE, FULL_SEED, MODELS, OUTPUT_DIR as OUT, RESULTS_DIR as RESULTS, result_name
from common.treesitter import get_parser
from evaluation.calculate_syntax_valid import is_syntactically_valid

OUT.mkdir(parents=True, exist_ok=True)
# task -> (language of the references, language of the inputs)
CASES = [("CRF", "java", "java"),
         ("CTrans", "csharp", "java"),
         ("refactor", "java", "java")]

lines = []
lines.append("=" * 78)
lines.append("SyntaxValid of the dataset itself (tree-sitter; same check as for the predictions)")
lines.append("=" * 78)
lines.append(f"{'task':10s} {'n':>6s} {'input valid':>12s} {'reference valid':>16s}")

for task, ref_lang, in_lang in CASES:
    f = RESULTS / task / "codebleu_score" / result_name(MODELS[0], "random", FULL_RATE, FULL_SEED)
    samples = json.load(f.open(encoding="utf-8"))["samples"]
    p_in, p_ref = get_parser(in_lang), get_parser(ref_lang)
    n = len(samples)
    ok_in = sum(1 for s in samples if is_syntactically_valid(s["input"], p_in))
    ok_ref = sum(1 for s in samples if is_syntactically_valid(s["reference"], p_ref))
    lines.append(f"{task:10s} {n:6d} {100*ok_in/n:11.1f}% {100*ok_ref/n:15.1f}%")

(OUT / "why_dataset_syntax.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
