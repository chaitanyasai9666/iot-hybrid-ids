# Adaptive Lightweight Hybrid IDS for IoT Networks

Major project (SRM IST, Dept. of Networking & Communications). Built on the base paper:
H. Zhang et al., "Lightweight IoT intrusion detection via feature and sample reduction with multi-client ensemble for zero-day attacks," *IEEE Access*, 2026.

## Status

| # | Improvement | Status |
|---|---|---|
| 1 | Rebuild the base paper (MI → PCA → k-means → LightGBM per client → voting/stacking) | Done |
| 2 | Class-aware data reduction (rare attacks keep more samples) | Done |
| 3 | Two-layer detection: Suricata rules + ML | To do |
| 4 | Zero-day detection: anomaly detector trained on benign traffic, leave-one-attack-out test | To do |
| 5 | Explainable alerts with SHAP | To do |
| 6 | Live attack testing from a Kali VM | To do |
| 7 | Telegram alerts and dashboard | To do |
| 8 | Lightweight check (latency, RAM, model size on a limited VM) | To do |

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Download the CICIoT2023 CSV files from https://www.unb.ca/cic/datasets/iotdataset-2023.html and put them in `data/CICIoT2023/` (the `data/` folder is not committed).

## Run

```powershell
.venv\Scripts\python run_experiment.py --data data/CICIoT2023 --max-rows-per-file 20000
```

This prints a per-class report for uniform reduction (base paper) and class-aware reduction (ours), with both voting and stacking, and saves `results/results.json`. Drop `--max-rows-per-file` for the full dataset (needs a lot of RAM).

## Code

- `ids/data.py`: load the CSVs, map 34 labels to 8 classes, clean the rows
- `ids/reduce.py`: k-means sample reduction with uniform and class-aware budgets
- `ids/model.py`: feature reduction, client split, LightGBM clients, voting and stacking
- `run_experiment.py`: trains both variants and compares them

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The tests use synthetic data, so they run without the dataset.
