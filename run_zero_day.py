"""Zero-day test: hide one attack class from training, then check if it still gets flagged.

Example:
    python run_zero_day.py --data data/CICIoT2023 --max-rows-per-file 20000
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from ids.data import clean, load_csvs
from ids.detector import is_anomaly, predict, train_bundle


def zero_day(X, y, seed=0, **train_kw):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xb = X_te[y_te == "Benign"]
    results = {}
    for held in sorted(c for c in np.unique(y) if c != "Benign"):
        b = train_bundle(X_tr[y_tr != held], y_tr[y_tr != held], seed=seed, **train_kw)
        Xh = X_te[y_te == held]
        ml = predict(b, Xh) != "Benign"
        both = ml | is_anomaly(b, Xh)
        false_alarm = (predict(b, Xb) != "Benign") | is_anomaly(b, Xb)
        results[held] = {
            "detected_ml_only": float(ml.mean()),
            "detected_ml_plus_anomaly": float(both.mean()),
            "benign_false_alarm_rate": float(false_alarm.mean()),
        }
        print(f"{held:12s} ML only {ml.mean():.3f} | ML + anomaly {both.mean():.3f} | "
              f"benign false alarms {false_alarm.mean():.3f}")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--max-rows-per-file", type=int, default=None)
    p.add_argument("--min-per-class", type=int, default=500)
    p.add_argument("--out", default="results/zero_day.json")
    a = p.parse_args()
    X, y, _ = clean(load_csvs(a.data, a.max_rows_per_file))
    results = zero_day(X, y, min_per_class=a.min_per_class)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
