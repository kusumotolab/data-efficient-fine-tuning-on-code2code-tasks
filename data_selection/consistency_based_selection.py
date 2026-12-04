#!/usr/bin/env python3
"""Consistency-based selection: distribution-preserving sampling over K-means clusters.

The 2-D PCA projection of the embeddings is clustered with K-means (K = 4,
``random_state=seed``, n_init=10). From every cluster, max(1, floor(|cluster| * r / 100))
examples are drawn uniformly at random, so the selected subset keeps the cluster
proportions of the full training set. The generator is re-seeded with ``seed`` for every rate.

Output: data/selected/{task}/consistency/seed{seed}/selected{rate}.jsonl
usage: python -m data_selection.consistency_based_selection {task} --seed 42
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from common.config import N_CLUSTERS, SELECTION_RATES, TASKS
from data_selection.selection_io import load_pool, output_dir, write_subset


def select_by_cluster(labels, rate, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for cluster in range(N_CLUSTERS):
        idx = np.where(labels == cluster)[0]
        if len(idx) == 0:
            continue
        m = max(1, int(len(idx) * rate / 100))
        selected.extend(rng.choice(idx, m, replace=False).tolist())
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", type=Path, default=None,
                    help="write under this directory instead of data/selected")
    args = ap.parse_args()

    pool = load_pool(args.task)
    labels = KMeans(n_clusters=N_CLUSTERS, random_state=args.seed, n_init=10).fit_predict(pool.pca_reduced)
    print(f"[INFO] K-means cluster sizes: {[int((labels == c).sum()) for c in range(N_CLUSTERS)]}")

    out = output_dir(args.task, "consistency", args.seed, args.out_root)
    for rate in SELECTION_RATES:
        write_subset(pool, select_by_cluster(labels, rate, args.seed), out / f"selected{rate}.jsonl")


if __name__ == "__main__":
    main()
