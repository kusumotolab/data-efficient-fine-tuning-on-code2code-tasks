#!/usr/bin/env python3
"""Supporting statistics for the discussion of the results.

(A) how close input and reference are in each task (how strong "copy the input" would be)
(B) output format of the full-data FT models (fences, empty or overlong outputs), and of the
    zero-shot base models for reference
(C) share of predictions that return the input unchanged

Input : results/{task}/codebleu_score/*.json
Output: outputs/why_stats.txt
usage : python -m analysis.investigate_why
"""
import json
import re
from collections import Counter

from common.config import FULL_RATE, FULL_SEED, MODEL_LABEL as MODELS, OUTPUT_DIR as OUT, RESULTS_DIR as RESULTS
from common.config import TASK_NAME, base_name, result_name

OUT.mkdir(parents=True, exist_ok=True)
TASKS = list(TASK_NAME.items())
FULL = lambda model: result_name(model, "random", FULL_RATE, FULL_SEED)
TOK = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|\S")

lines = []


def tok(s):
    return TOK.findall(s or "")


def dice(a, b):
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    return 2 * inter / (len(a) + len(b)) if (a or b) else 1.0


def ngram_overlap(a, b, n=4):
    if len(a) < n or len(b) < n:
        return 0.0
    ca = Counter(tuple(a[i:i + n]) for i in range(len(a) - n + 1))
    cb = Counter(tuple(b[i:i + n]) for i in range(len(b) - n + 1))
    inter = sum((ca & cb).values())
    return inter / max(1, sum(cb.values()))


# ---------------------------------------------------------------- (A)
lines.append("=" * 78)
lines.append("(A) closeness of input and reference (whole test set; how strong copying the input would be)")
lines.append("=" * 78)
for task_dir, task in TASKS:
    f = RESULTS / task_dir / "codebleu_score" / FULL(next(iter(MODELS)))
    samples = json.load(f.open(encoding="utf-8"))["samples"]
    d, g4, ex, li, lr = [], [], 0, [], []
    for s in samples:
        a, b = tok(s["input"]), tok(s["reference"])
        d.append(dice(a, b))
        g4.append(ngram_overlap(a, b))
        ex += (s["input"].split() == s["reference"].split())
        li.append(len(a))
        lr.append(len(b))
    n = len(samples)
    lines.append(f"{task:12s} n={n:5d}  "
                 f"token Dice={sum(d)/n:.3f}  4-gram overlap={sum(g4)/n:.3f}  "
                 f"input==reference={100*ex/n:.1f}%  "
                 f"len(input)={sum(li)/n:.1f}  len(reference)={sum(lr)/n:.1f}")

# ---------------------------------------------------------------- (B)
lines.append("")
lines.append("=" * 78)
lines.append("(B) output format of the full-data FT models (random 100%, seed42)")
lines.append("=" * 78)
lines.append(f"{'task':12s} {'model':22s} {'fence':>7s} {'empty':>7s} {'len ratio':>10s} {'>2x ref':>8s}")
for task_dir, task in TASKS:
    for model, label in MODELS.items():
        p = RESULTS / task_dir / "codebleu_score" / FULL(model)
        if not p.exists():
            continue
        samples = json.load(p.open(encoding="utf-8"))["samples"]
        n = len(samples)
        fence = sum(1 for s in samples if "```" in (s["prediction"] or ""))
        empty = sum(1 for s in samples if not (s["prediction"] or "").strip())
        ratios, over = [], 0
        for s in samples:
            lp, lr_ = len(tok(s["prediction"])), max(1, len(tok(s["reference"])))
            ratios.append(lp / lr_)
            over += (lp > 2 * lr_)
        lines.append(f"{task:12s} {label:22s} {100*fence/n:6.1f}% {100*empty/n:6.1f}% "
                     f"{sum(ratios)/n:10.2f} {100*over/n:7.1f}%")

lines.append("")
lines.append("  for reference: the same statistics of the base models (no fine-tuning)")
lines.append(f"{'task':12s} {'model':22s} {'fence':>7s} {'empty':>7s} {'len ratio':>10s} {'>2x ref':>8s}")
for task_dir, task in TASKS:
    for model, label in MODELS.items():
        p = RESULTS / task_dir / "codebleu_score" / base_name(model)
        if not p.exists():
            continue
        samples = json.load(p.open(encoding="utf-8"))["samples"]
        n = len(samples)
        fence = sum(1 for s in samples if "```" in (s["prediction"] or ""))
        empty = sum(1 for s in samples if not (s["prediction"] or "").strip())
        ratios, over = [], 0
        for s in samples:
            lp, lr_ = len(tok(s["prediction"])), max(1, len(tok(s["reference"])))
            ratios.append(lp / lr_)
            over += (lp > 2 * lr_)
        lines.append(f"{task:12s} {label:22s} {100*fence/n:6.1f}% {100*empty/n:6.1f}% "
                     f"{sum(ratios)/n:10.2f} {100*over/n:7.1f}%")

# ---------------------------------------------------------------- (C)
lines.append("")
lines.append("=" * 78)
lines.append("(C) share of predictions that return the input unchanged")
lines.append("=" * 78)
lines.append(f"{'task':12s} {'model':22s} {'pred==input':>12s} {'Dice(pred,input)':>18s}")
for task_dir, task in TASKS:
    for model, label in MODELS.items():
        p = RESULTS / task_dir / "codebleu_score" / FULL(model)
        if not p.exists():
            continue
        samples = json.load(p.open(encoding="utf-8"))["samples"]
        n = len(samples)
        same = sum(1 for s in samples
                   if (s["prediction"] or "").split() == s["input"].split())
        dd = [dice(tok(s["prediction"]), tok(s["input"])) for s in samples]
        lines.append(f"{task:12s} {label:22s} {100*same/n:11.1f}% {sum(dd)/n:18.3f}")

(OUT / "why_stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
