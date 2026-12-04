#!/usr/bin/env python3
"""Post-hoc check of the number of clusters K used by the consistency and dual methods.

For each task, run K-means on the same 2-D PCA embeddings (data/pca/{task}/pca_result.npz)
for K = 2..10 and report the inertia (elbow), the silhouette coefficient, the
Calinski-Harabasz index, and the Davies-Bouldin index.

Input : data/pca/{task}/pca_result.npz
Output: outputs/kmeans_k_check.csv
usage : python -m analysis.check_kmeans_k   (several minutes)
"""
import csv

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

from common.config import OUTPUT_DIR as OUT, PCA_DIR, SEEDS

TASKS = {"CRF": "bug fixing", "CTrans": "code translation", "refactor": "refactoring"}
KS = range(2, 11)
SIL_SAMPLE = 10000


def elbow(ks, inertia):
    """Kneedle-style elbow: the K farthest from the line between the two ends."""
    x = np.array(ks, float)
    y = np.array(inertia, float)
    x = (x - x[0]) / (x[-1] - x[0])
    y = (y - y[-1]) / (y[0] - y[-1])
    dist = (1 - x) - y          # distance below the straight line from (0,1) to (1,0)
    return list(ks)[int(np.argmax(dist))]


rows = []
for task, name in TASKS.items():
    X = np.load(PCA_DIR / task / "pca_result.npz", allow_pickle=True)["pca_reduced"]
    inertias = []
    for k in KS:
        sil, ch, db, ine = [], [], [], []
        for s in SEEDS:
            km = KMeans(n_clusters=k, random_state=s, n_init=10).fit(X)
            lab = km.labels_
            ine.append(km.inertia_)
            sil.append(silhouette_score(X, lab, sample_size=min(SIL_SAMPLE, len(X)),
                                        random_state=s))
            ch.append(calinski_harabasz_score(X, lab))
            db.append(davies_bouldin_score(X, lab))
        inertias.append(np.mean(ine))
        rows.append(dict(task=name, n=len(X), k=k, inertia=np.mean(ine),
                         silhouette=np.mean(sil), silhouette_sd=np.std(sil),
                         calinski_harabasz=np.mean(ch), davies_bouldin=np.mean(db)))
    best = [r for r in rows if r["task"] == name]
    print(f"== {name} (n={len(X)}) ==")
    for r in best:
        print(f"K={r['k']:2d} inertia={r['inertia']:.4g} sil={r['silhouette']:.3f}"
              f"(sd {r['silhouette_sd']:.3f}) CH={r['calinski_harabasz']:.0f}"
              f" DB={r['davies_bouldin']:.3f}")
    print("best K: silhouette", max(best, key=lambda r: r["silhouette"])["k"],
          "| CH", max(best, key=lambda r: r["calinski_harabasz"])["k"],
          "| DB", min(best, key=lambda r: r["davies_bouldin"])["k"],
          "| elbow", elbow(list(KS), inertias))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "kmeans_k_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
