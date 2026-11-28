"""Compare base-paper uniform reduction vs our class-aware reduction on CICIoT2023.

Example:
    python run_experiment.py --data data/CICIoT2023 --max-rows-per-file 20000
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from ids.data import clean, load_csvs
from ids.model import feature_reducer, fit_stacker, split_clients, stack, train_clients, vote
from ids.reduce import class_aware_budgets, kmeans_reduce, uniform_budgets


def evaluate(X, y, ratio=0.1, n_clients=3, min_per_class=500, seed=0):
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    # Validation split trains the stacking meta-model.
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.1, stratify=y_tmp, random_state=seed)

    reducer = feature_reducer(X_train, y_train, seed=seed)
    Z_train, Z_val, Z_test = (reducer.transform(a) for a in (X_train, X_val, X_test))
    classes = sorted(np.unique(y))

    results = {}
    for name, budgets in {
        "uniform (base paper)": uniform_budgets(y_train, ratio),
        "class-aware (ours)": class_aware_budgets(y_train, ratio, min_per_class),
    }.items():
        keep = kmeans_reduce(Z_train, y_train, budgets, seed=seed)
        Zr, yr = Z_train[keep], y_train[keep]
        models = train_clients(Zr, yr, split_clients(yr, n_clients, seed), seed)
        stacker = fit_stacker(models, Z_val, y_val, classes)
        for ens, pred in {"voting": vote(models, Z_test, classes),
                          "stacking": stack(models, stacker, Z_test, classes)}.items():
            key = f"{name} / {ens}"
            results[key] = {
                "kept_rows": int(len(keep)),
                "macro_f1": float(f1_score(y_test, pred, average="macro")),
                "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            }
            print(f"\n=== {key}  (kept {len(keep)} of {len(y_train)} rows)")
            print(classification_report(y_test, pred, digits=4, zero_division=0))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Folder with CICIoT2023 CSV files")
    p.add_argument("--max-rows-per-file", type=int, default=None)
    p.add_argument("--ratio", type=float, default=0.1)
    p.add_argument("--clients", type=int, default=3)
    p.add_argument("--min-per-class", type=int, default=500)
    p.add_argument("--out", default="results/results.json")
    a = p.parse_args()

    X, y, _ = clean(load_csvs(a.data, a.max_rows_per_file))
    results = evaluate(X, y, a.ratio, a.clients, a.min_per_class)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print("\nMacro-F1:", {k: round(v["macro_f1"], 4) for k, v in results.items()})


if __name__ == "__main__":
    main()
