#!/usr/bin/env python3
"""Random selection: a uniform random sample of r % of the training set.

The subsets of all rates are drawn one after another from a single generator
(``random.seed(seed)``; rates 10, 20, ..., 90, 100 in this order), so the order of RATES
matters for reproducing data/selected/{task}/random/.
--legacy-rate-order draws in the earlier order 1, 5, 10, ..., 90 (see README, "Provenance": the
code-translation subsets used for the CodeLlama / Qwen random runs were drawn this way); use it
with --out-root, e.g. --out-root data/selected_legacy.

Output: data/selected/{task}/random/seed{seed}/selected{rate}.jsonl
usage: python -m data_selection.random_selection {task} --seed 42
"""
import argparse
import random
from pathlib import Path

from common.config import SELECTION_RATES, TASKS
from data_selection.selection_io import load_pool, output_dir, write_subset

RATES = SELECTION_RATES + [100]
LEGACY_RATES = [1, 5] + SELECTION_RATES


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--legacy-rate-order", action="store_true",
                    help="draw the rates in the order 1, 5, 10, ..., 90 (earlier version)")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="write under this directory instead of data/selected")
    args = ap.parse_args()

    pool = load_pool(args.task)
    total = len(pool)
    out = output_dir(args.task, "random", args.seed, args.out_root)

    random.seed(args.seed)
    for rate in (LEGACY_RATES if args.legacy_rate_order else RATES):
        m = max(1, int(total * rate / 100))
        write_subset(pool, random.sample(range(total), m), out / f"selected{rate}.jsonl")


if __name__ == "__main__":
    main()
