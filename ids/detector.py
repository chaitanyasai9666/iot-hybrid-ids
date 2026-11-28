"""The full detector: base-paper ML + class-aware reduction + zero-day anomaly layer + explanations.

A trained detector is a plain dict ("bundle") so it can be saved with joblib.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from ids.model import feature_reducer, fit_stacker, split_clients, stack, train_clients, vote
from ids.reduce import class_aware_budgets, kmeans_reduce, uniform_budgets

UNKNOWN = "Unknown (possible zero-day)"


def train_bundle(X, y, feature_names=None, reduction="class_aware", ratio=0.1, n_clients=3,
                 min_per_class=500, contamination=0.01, seed=0):
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.1, stratify=y, random_state=seed)
    reducer = feature_reducer(X_tr, y_tr, seed=seed)
    Z_tr, Z_val = reducer.transform(X_tr), reducer.transform(X_val)

    budgets = (class_aware_budgets(y_tr, ratio, min_per_class) if reduction == "class_aware"
               else uniform_budgets(y_tr, ratio))
    keep = kmeans_reduce(Z_tr, y_tr, budgets, seed=seed)
    Zr, yr = Z_tr[keep], y_tr[keep]
    classes = sorted(np.unique(y))
    models = train_clients(Zr, yr, split_clients(yr, n_clients, seed), seed)

    benign = X_tr[y_tr == "Benign"]
    return {
        "reducer": reducer,
        "models": models,
        "stacker": fit_stacker(models, Z_val, y_val, classes),
        "classes": classes,
        # Zero-day layer: learns only what normal traffic looks like.
        "anomaly": IsolationForest(contamination=contamination, random_state=seed).fit(reducer.transform(benign)),
        "feature_names": list(feature_names) if feature_names is not None else [f"f{i}" for i in range(X.shape[1])],
        "benign_mean": benign.mean(axis=0),
        "benign_std": benign.std(axis=0),
        "kept_rows": int(len(keep)),
    }


def predict(bundle, X, ensemble="stacking"):
    Z = bundle["reducer"].transform(X)
    if ensemble == "voting":
        return vote(bundle["models"], Z, bundle["classes"])
    return stack(bundle["models"], bundle["stacker"], Z, bundle["classes"])


def is_anomaly(bundle, X):
    return bundle["anomaly"].predict(bundle["reducer"].transform(X)) == -1


def explain(bundle, x, label, top=3):
    """Top features behind one alert, as readable text.

    ML alerts: LightGBM's built-in SHAP values (pred_contrib) on the PCA components, mapped back to the
    original features through the PCA loadings. Anomaly alerts: features furthest from normal traffic.
    shortcut: the PCA mapping is an approximation; for exact SHAP train on raw features.
    """
    pipe = bundle["reducer"]
    sel = np.flatnonzero(pipe.named_steps["selectkbest"].get_support())
    mean, std = bundle["benign_mean"], bundle["benign_std"]

    if label in bundle["classes"]:
        z = pipe.transform(x[None])
        candidates = [m for m in bundle["models"] if label in m.classes_]
        model = max(candidates, key=lambda m: m.predict_proba(z)[0][list(m.classes_).index(label)])
        k = list(model.classes_).index(label)
        contrib = model.booster_.predict(z, pred_contrib=True)
        if len(model.classes_) == 2:  # binary model: one block for the positive class
            c = contrib[0, :-1] * (1 if k == 1 else -1)
        else:
            c = contrib.reshape(len(model.classes_), -1)[k, :-1]
        score = np.abs(c) @ np.abs(pipe.named_steps["pca"].components_)
    else:
        score = np.abs(x[sel] - mean[sel]) / (std[sel] + 1e-9)

    names = bundle["feature_names"]
    cols = sel[np.argsort(score)[::-1][:top]]
    return ", ".join(f"{names[c]}={x[c]:.3g} (normal ~{mean[c]:.3g})" for c in cols)


def decide(bundle, X, src_ips):
    """Run ML + anomaly layers on feature rows. Returns one alert dict per suspicious row."""
    labels = predict(bundle, X)
    anomalous = is_anomaly(bundle, X)
    alerts = []
    for i, (label, anom) in enumerate(zip(labels, anomalous)):
        if label != "Benign":
            layer = "ml"
        elif anom:
            layer, label = "anomaly", UNKNOWN
        else:
            continue
        alerts.append({"src_ip": src_ips[i], "layer": layer, "label": str(label),
                       "reason": explain(bundle, X[i], label)})
    return alerts
