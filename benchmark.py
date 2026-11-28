"""Lightweight check: model size, load time, per-window latency, throughput and peak memory.

Run it inside a small container to mimic an IoT gateway:
    docker run --rm --cpus=1 --memory=512m -v "${PWD}/models:/app/models" iot-ids benchmark.py
"""
import argparse
import json
import os
import time

import joblib
import numpy as np

from ids.detector import decide


def peak_memory_mb():
    try:
        import resource  # Linux / macOS only
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        return None


def benchmark(model_path, rows=1000, seed=0):
    t0 = time.perf_counter()
    bundle = joblib.load(model_path)
    load_s = time.perf_counter() - t0

    # Rows near normal traffic, plus some noise so some of them raise alerts (explanations included).
    rng = np.random.default_rng(seed)
    X = (bundle["benign_mean"] + rng.normal(0, 1, (rows, len(bundle["feature_names"]))) * bundle["benign_std"])
    X = X.astype(np.float32)

    lat = []
    for i in range(min(rows, 300)):
        t = time.perf_counter()
        decide(bundle, X[i:i + 1], ["bench"])
        lat.append((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    decide(bundle, X, ["bench"] * rows)
    batch_s = time.perf_counter() - t

    return {
        "model_size_kb": round(os.path.getsize(model_path) / 1024, 1),
        "load_time_s": round(load_s, 3),
        "latency_ms_avg": round(float(np.mean(lat)), 2),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "throughput_windows_per_s": round(rows / batch_s, 1),
        "peak_memory_mb": peak_memory_mb(),
        "cpu_count": os.cpu_count(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ids.joblib")
    p.add_argument("--rows", type=int, default=1000)
    a = p.parse_args()
    print(json.dumps(benchmark(a.model, a.rows), indent=2))


if __name__ == "__main__":
    main()
