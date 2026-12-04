#!/usr/bin/env python3
"""Complexity-based selection: the r % of the training set with the highest complexity.

Examples are sorted by cyclomatic complexity (descending, ``np.argsort(...)[::-1]``) and the
first floor(N * r / 100) are taken. Deterministic (no seed).

Output: data/selected/{task}/complexity/selected{rate}.jsonl
usage: python -m data_selection.complexity_based_selection {task}
"""
import argparse
from pathlib import Path

import numpy as np

from common.config import SELECTION_RATES, TASKS
from data_selection.selection_io import load_pool, output_dir, write_subset


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--out-root", type=Path, default=None,
                    help="write under this directory instead of data/selected")
    args = ap.parse_args()

    pool = load_pool(args.task)
    order = np.argsort(pool.complexity)[::-1]
    out = output_dir(args.task, "complexity", None, args.out_root)
    for rate in SELECTION_RATES:
        k = int(len(pool) * rate / 100)
        write_subset(pool, order[:k], out / f"selected{rate}.jsonl")


if __name__ == "__main__":
    main()
