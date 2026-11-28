"""Base paper model: MI feature selection -> PCA -> one LightGBM per client -> voting / stacking."""
from functools import partial

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def feature_reducer(X, y, k_best=20, n_components=9, fit_rows=50_000, seed=0):
    """Scale -> keep the k_best features by mutual information -> PCA. Fit on a sample (MI is slow)."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), size=min(fit_rows, len(X)), replace=False)
    k_best = min(k_best, X.shape[1])
    mi = partial(mutual_info_classif, random_state=seed)  # partial (not lambda) so joblib can save it
    return make_pipeline(
        StandardScaler(),
        SelectKBest(mi, k=k_best),
        PCA(n_components=min(n_components, k_best), random_state=seed),
    ).fit(X[rows], y[rows])


def split_clients(y, n_clients, seed=0):
    """Each client sees only some attack classes, plus its share of benign traffic.

    Returns a list of row-index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    attacks = [c for c in np.unique(y) if c != "Benign"]
    rng.shuffle(attacks)
    benign = rng.permutation(np.flatnonzero(y == "Benign"))
    clients = []
    for i in range(n_clients):
        mine = np.isin(y, attacks[i::n_clients])
        clients.append(np.concatenate([np.flatnonzero(mine), benign[i::n_clients]]))
    return clients


def train_clients(X, y, clients, seed=0):
    return [
        LGBMClassifier(n_estimators=100, random_state=seed, verbose=-1).fit(X[idx], y[idx])
        for idx in clients
    ]


def aligned_proba(models, X, classes):
    """Stack each client's probabilities into one (n_rows, n_clients * n_classes) matrix.

    A client that never saw a class gives it probability 0.
    """
    col = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(models), len(X), len(classes)))
    for m, model in enumerate(models):
        out[m][:, [col[c] for c in model.classes_]] = model.predict_proba(X)
    return out


def vote(models, X, classes):
    return np.asarray(classes)[aligned_proba(models, X, classes).mean(axis=0).argmax(axis=1)]


def fit_stacker(models, X_val, y_val, classes):
    P = aligned_proba(models, X_val, classes)
    return LogisticRegression(max_iter=1000).fit(np.hstack(P), y_val)


def stack(models, stacker, X, classes):
    return stacker.predict(np.hstack(aligned_proba(models, X, classes)))
