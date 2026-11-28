"""Sample reduction with k-means.

uniform_budgets    -> base paper: every class keeps the same fraction (e.g. 10%).
class_aware_budgets -> our improvement: rare classes keep more, huge classes (DDoS) keep less.
"""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin


def uniform_budgets(y, ratio):
    classes, counts = np.unique(y, return_counts=True)
    return {c: max(1, int(round(n * ratio))) for c, n in zip(classes, counts)}


def class_aware_budgets(y, ratio, min_per_class=500):
    """Same total budget as uniform, but shared by sqrt(class size), with a floor per class."""
    classes, counts = np.unique(y, return_counts=True)
    total = ratio * counts.sum()
    weights = np.sqrt(counts) / np.sqrt(counts).sum()
    return {
        c: int(min(n, max(min(min_per_class, n), round(total * w))))
        for c, n, w in zip(classes, counts, weights)
    }


def kmeans_reduce(X, y, budgets, seed=0):
    """For each class, cluster into k=budget groups and keep the real row nearest each centre.

    Returns the indices of the kept rows.
    """
    keep = []
    for c, k in budgets.items():
        idx = np.flatnonzero(y == c)
        if k >= len(idx):
            keep.append(idx)
            continue
        Xc = X[idx]
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=1, batch_size=max(1024, 3 * k)).fit(Xc)
        nearest = np.unique(pairwise_distances_argmin(km.cluster_centers_, Xc))
        keep.append(idx[nearest])
    return np.sort(np.concatenate(keep))
