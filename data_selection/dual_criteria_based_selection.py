#!/usr/bin/env python3
"""Dual-criteria selection: the most complex examples of every K-means cluster.

The 2-D PCA projection is clustered with K-means (K = 4, n_init=10). From every cluster the
max(1, floor(|cluster| * r / 100)) examples with the highest complexity are taken, so the
subset keeps the cluster proportions (consistency) while preferring complex code (complexity).

Note on reproducibility: the K-means run behind the shipped subsets was *not* seeded
(``random_state=None``, the default here). Re-running this script can therefore yield a
slightly different partition; use the shipped data/selected/{task}/dual/ to reproduce the
paper, or pass --kmeans-seed for a deterministic run.

Output: data/selected/{task}/dual/selected{rate}.jsonl
usage: python -m data_selection.dual_criteria_based_selection {task} [--kmeans-seed S]
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from common.config import N_CLUSTERS, SELECTION_RATES, TASKS
from data_selection.selection_io import load_pool, output_dir, write_subset


def select_high_complexity_balanced(complexity, labels, rate):
    selected = []
    for cluster in range(N_CLUSTERS):
        idx = np.where(labels == cluster)[0]
        if len(idx) == 0:
            continue
        m = max(1, int(len(idx) * rate / 100))
        selected.extend(idx[np.argsort(-complexity[idx])][:m].tolist())
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--kmeans-seed", type=int, default=None,
                    help="random_state of K-means (default: unseeded, as for the shipped subsets)")
    ap.add_argument("--out-root", type=Path, default=None,
                    help="write under this directory instead of data/selected")
    args = ap.parse_args()

    pool = load_pool(args.task)
    labels = KMeans(n_clusters=N_CLUSTERS, random_state=args.kmeans_seed, n_init=10).fit_predict(pool.pca_reduced)
    print(f"[INFO] K-means cluster sizes: {[int((labels == c).sum()) for c in range(N_CLUSTERS)]}")

    out = output_dir(args.task, "dual", None, args.out_root)
    for rate in SELECTION_RATES:
        write_subset(pool, select_high_complexity_balanced(pool.complexity, labels, rate),
                     out / f"selected{rate}.jsonl")


if __name__ == "__main__":
    main()
