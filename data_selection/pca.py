#!/usr/bin/env python3
"""Step 3 of data selection: project the embeddings onto their first two principal components.

Input : data/intermediate/{task}/embedding.npz
Output: data/pca/{task}/pca_result.npz with
          input_src, output_src, complexity, pca_reduced (N x 2)[, instruction_src]
        data/pca/{task}/pca_scatter.svg (scatter plot of the projection)

usage: python -m data_selection.pca {CRF|CTrans|refactor}
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from common.config import INTERMEDIATE_DIR, PCA_DIR, TASKS


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    args = ap.parse_args()

    data = np.load(INTERMEDIATE_DIR / args.task / "embedding.npz", allow_pickle=True)
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(data["embedding"])
    print(f"[INFO] PCA done. explained variance ratio: {pca.explained_variance_ratio_}")

    out_dir = PCA_DIR / args.task
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.scatter(reduced[:, 0], reduced[:, 1], s=5)
    plt.savefig(out_dir / "pca_scatter.svg", format="svg")
    plt.close()

    save = dict(input_src=data["input_src"], output_src=data["output_src"],
                complexity=data["complexity"], pca_reduced=reduced)
    if "instruction_src" in data.files:
        save["instruction_src"] = data["instruction_src"]
    np.savez(out_dir / "pca_result.npz", **save)
    print(f"[INFO] saved {out_dir / 'pca_result.npz'} ({len(reduced)} samples)")


if __name__ == "__main__":
    main()
