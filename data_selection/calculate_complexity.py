#!/usr/bin/env python3
"""Step 1 of data selection: cyclomatic complexity of every training input.

The complexity of an example is the cyclomatic complexity of its *input* code,
counted with keyword / operator regular expressions after removing comments
(1 + number of if / else if / for / foreach / while / do / case / catch / ?? / ? / && / ||).

Input : data/original/{task}/... (training split, one example per line; see common.config.TRAIN_FILES)
Output: data/intermediate/{task}/complexity.npz with
          input_source_codes, output_source_codes, complexities[, instruction_source_codes]

usage: python -m data_selection.calculate_complexity {CRF|CTrans|refactor}
"""
import argparse
import re

import numpy as np

from common.config import INTERMEDIATE_DIR, ORIGINAL_DIR, TASKS, TRAIN_FILES

CYCLOMATIC_KEYWORDS = [
    r'\bif\b', r'\belse\s+if\b', r'\belif\b',
    r'\bfor\b', r'\bforeach\b', r'\bwhile\b', r'\bdo\b',
    r'\bcase\b', r'\bcatch\b',
    r'\?\?', r'\?',
    r'&&', r'\|\|',
]


def strip_comments(source: str) -> str:
    """Replace // and /* */ comments with a blank (string literals are kept as is)."""
    result = []
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        if ch == '\n':
            result.append(ch)
            i += 1
            continue
        if ch == '/' and i + 1 < n and source[i + 1] == '/':
            while i < n and source[i] != '\n':
                i += 1
            result.append(" ")
            continue
        if ch == '/' and i + 1 < n and source[i + 1] == '*':
            i += 2
            while i < n:
                if source[i] == '\n':
                    result.append('\n')
                if source[i] == '*' and i + 1 < n and source[i + 1] == '/':
                    i += 2
                    break
                i += 1
            result.append(" ")
            continue
        result.append(ch)
        i += 1
    return "".join(result)


def cyclomatic_complexity(code: str) -> int:
    return 1 + sum(len(re.findall(pat, code)) for pat in CYCLOMATIC_KEYWORDS)


def read_lines(path):
    """Non-empty lines, stripped (one example per line)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    args = ap.parse_args()

    in_file, out_file, instr_file = TRAIN_FILES[args.task]
    inputs = read_lines(ORIGINAL_DIR / in_file)
    outputs = read_lines(ORIGINAL_DIR / out_file)
    assert len(inputs) == len(outputs), f"line count differs: {len(inputs)} vs {len(outputs)}"
    complexities = [cyclomatic_complexity(strip_comments(src)) for src in inputs]

    data = {
        "input_source_codes": np.array(inputs),
        "output_source_codes": np.array(outputs),
        "complexities": np.array(complexities),
    }
    if instr_file is not None:
        instructions = read_lines(ORIGINAL_DIR / instr_file)
        assert len(instructions) == len(inputs)
        data["instruction_source_codes"] = np.array(instructions)

    out_path = INTERMEDIATE_DIR / args.task / "complexity.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **data)
    print(f"saved: {out_path} ({len(inputs)} samples)")


if __name__ == "__main__":
    main()
