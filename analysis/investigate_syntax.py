#!/usr/bin/env python3
"""What happens in the conditions with a low SyntaxValid (full-data FT models).

Cases: bug fixing / CodeLlama and DeepSeek, refactoring / all models, translation / DeepSeek.
For the invalid predictions: how often the input is returned unchanged and how often the
curly braces are unbalanced; the brace balance of the references is given for comparison.

Input : results/{task}/syntax_valid_score/*.json (flags) and codebleu_score/*.json (code)
Output: outputs/why_syntax.txt
usage : python -m analysis.investigate_syntax
"""
import json

from common.config import FULL_RATE, FULL_SEED, MODELS as ALL_MODELS, OUTPUT_DIR as OUT, RESULTS_DIR as RESULTS
from common.config import result_name

OUT.mkdir(parents=True, exist_ok=True)
CASES = [
    ("CRF", "codellama-7b-instruct-hf", "CodeLlama-7B"),
    ("CRF", "deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B"),
    ("refactor", "codellama-7b-instruct-hf", "CodeLlama-7B"),
    ("refactor", "deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B"),
    ("refactor", "qwen2.5-coder-7b-instruct", "Qwen2.5-Coder-7B"),
    ("CTrans", "deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B"),
]


def load_with_code(task, name):
    """Samples of syntax_valid_score/{name} joined with input/reference/prediction from codebleu_score/."""
    flags = json.load((RESULTS / task / "syntax_valid_score" / name).open(encoding="utf-8"))["samples"]
    code = {s["id"]: s for s in json.load((RESULTS / task / "codebleu_score" / name).open(encoding="utf-8"))["samples"]}
    return [{**{k: code[s["id"]][k] for k in ("input", "reference", "prediction")}, **s} for s in flags]


lines = []
lines.append("=" * 78)
lines.append("conditions with a low SyntaxValid (full-data FT, random 100%, seed42)")
lines.append("=" * 78)
lines.append(f"{'task':10s} {'model':22s} {'invalid':>8s} {'pred==in':>9s} "
             f"{'of invalid: pred==in':>21s} {'trailing brace imbalance':>25s}")

examples = []
for task, model, label in CASES:
    name = result_name(model, "random", FULL_RATE, FULL_SEED)
    if not (RESULTS / task / "syntax_valid_score" / name).exists():
        continue
    samples = load_with_code(task, name)
    n = len(samples)
    invalid = [s for s in samples if not s["syntax_valid"]]
    same_in = sum(1 for s in samples if (s["prediction"] or "").split() == s["input"].split())
    inv_same = sum(1 for s in invalid if (s["prediction"] or "").split() == s["input"].split())

    def imbalance(t):
        return (t or "").count("{") - (t or "").count("}")
    imb = sum(1 for s in invalid if imbalance(s["prediction"]) != 0)
    lines.append(f"{task:10s} {label:22s} {100*len(invalid)/n:7.1f}% {100*same_in/n:8.1f}% "
                 f"{(100*inv_same/len(invalid) if invalid else 0):20.1f}% "
                 f"{(100*imb/len(invalid) if invalid else 0):24.1f}%")
    if invalid:
        s = invalid[0]
        examples.append((task, label, s["input"][:300], s["prediction"][:300]))

# brace balance of the references (is the problem in the dataset?)
lines.append("")
lines.append("The references are not parsed here (see check_ref_syntax.py);")
lines.append("only the balance of their curly braces is compared.")
lines.append(f"{'task':10s} {'ref brace imbalance != 0':>26s}")
for task in ["CRF", "CTrans", "refactor"]:
    samples = load_with_code(task, result_name(ALL_MODELS[0], "random", FULL_RATE, FULL_SEED))
    bad = sum(1 for s in samples
              if (s["reference"].count("{") - s["reference"].count("}")) != 0)
    lines.append(f"{task:10s} {100*bad/len(samples):25.1f}%")

lines.append("")
lines.append("=" * 78)
lines.append("examples of predictions judged invalid (first 300 characters)")
lines.append("=" * 78)
for task, label, inp, pred in examples:
    lines.append(f"--- {task} / {label}")
    lines.append(f"  INPUT : {inp}")
    lines.append(f"  PRED  : {pred}")
    lines.append("")

(OUT / "why_syntax.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
