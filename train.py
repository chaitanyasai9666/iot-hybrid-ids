"""Train the final detector and save it for the live sensor and the benchmark.

    python train.py --data data/CICIoT2023 --features live --out models/ids.joblib

--features live  uses only the features the live sensor can compute (needed for live testing).
--features all   uses every dataset feature (best offline accuracy).
"""
import argparse
from pathlib import Path

import joblib

from ids.data import clean, load_csvs
from ids.detector import train_bundle
from ids.features_live import LIVE_FEATURES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--max-rows-per-file", type=int, default=None)
    p.add_argument("--features", choices=["live", "all"], default="live")
    p.add_argument("--min-per-class", type=int, default=500)
    p.add_argument("--out", default="models/ids.joblib")
    a = p.parse_args()

    columns = LIVE_FEATURES if a.features == "live" else None
    X, y, names = clean(load_csvs(a.data, a.max_rows_per_file), columns=columns)
    bundle = train_bundle(X, y, names, min_per_class=a.min_per_class)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.out)
    print(f"Saved detector ({len(names)} features, {bundle['kept_rows']} training rows) to {a.out}")


if __name__ == "__main__":
    main()
