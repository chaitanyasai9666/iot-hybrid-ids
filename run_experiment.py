"""Compare base-paper uniform reduction vs our class-aware reduction on CICIoT2023.

Example:
    python run_experiment.py --data data/CICIoT2023 --max-rows-per-file 20000
"""
import argparse
import json
from pathlib import Path

from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from ids.data import clean, load_csvs
from ids.detector import predict, train_bundle


def evaluate(X, y, ratio=0.1, n_clients=3, min_per_class=500, seed=0):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    results = {}
    for name, reduction in {"uniform (base paper)": "uniform", "class-aware (ours)": "class_aware"}.items():
        b = train_bundle(X_train, y_train, reduction=reduction, ratio=ratio, n_clients=n_clients,
                         min_per_class=min_per_class, seed=seed)
        for ens in ("voting", "stacking"):
            pred = predict(b, X_test, ens)
            key = f"{name} / {ens}"
            results[key] = {
                "kept_rows": b["kept_rows"],
                "macro_f1": float(f1_score(y_test, pred, average="macro")),
                "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            }
            print(f"\n=== {key}  (kept {b['kept_rows']} rows)")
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
