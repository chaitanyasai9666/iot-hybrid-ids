# Adaptive Lightweight Hybrid IDS for IoT Networks

Major project (SRM IST, Dept. of Networking & Communications). Built on the base paper:
H. Zhang et al., "Lightweight IoT intrusion detection via feature and sample reduction with multi-client ensemble for zero-day attacks," *IEEE Access*, 2026.

## Improvements over the base paper

| # | Improvement | Where |
|---|---|---|
| 1 | Rebuild the base paper: MI → PCA → k-means → LightGBM per client → voting / stacking | `ids/model.py`, `ids/reduce.py` |
| 2 | Class-aware data reduction: rare attacks keep more samples | `ids/reduce.py`, `run_experiment.py` |
| 3 | Two-layer detection: Suricata rules (layer 1) + ML (layer 2) | `rules/iot.rules`, `ids/suricata.py`, `live_ids.py` |
| 4 | Zero-day detection: Isolation Forest trained on normal traffic only; leave-one-attack-out test | `ids/detector.py`, `run_zero_day.py` |
| 5 | Explainable alerts: LightGBM SHAP values (or distance from normal for anomalies) → top 3 features | `ids/detector.py` (`explain`) |
| 6 | Live attack testing from a Kali VM | `live_ids.py`, `docs/lab.md` |
| 7 | Telegram alerts and dashboard | `ids/alerts.py`, `dashboard.py` |
| 8 | Lightweight check: size, latency, throughput, memory on a 1-CPU / 512 MB container | `benchmark.py`, `Dockerfile` |

## How a decision is made

1. **Suricata** matches known attacks (scans, floods, brute force) → alert, layer `rules`.
2. Otherwise each window of 10 packets from one source IP becomes a feature row → **ML ensemble** names the attack class → layer `ml`.
3. If ML says "Benign" but the **anomaly detector** says it doesn't look like normal traffic → `Unknown (possible zero-day)`, layer `anomaly`.
4. Every alert carries the top 3 features that caused it, goes to `results/alerts.jsonl`, the dashboard and Telegram (repeats are held back for 30 s).

## Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Download the CICIoT2023 CSV files from https://www.unb.ca/cic/datasets/iotdataset-2023.html into `data/CICIoT2023/` (not committed).

## Offline experiments (results for the report)

```powershell
.venv\Scripts\python run_experiment.py --data data/CICIoT2023 --max-rows-per-file 20000
.venv\Scripts\python run_zero_day.py --data data/CICIoT2023 --max-rows-per-file 20000
```

- `run_experiment.py`: base paper (uniform 10%) vs ours (class-aware), voting and stacking, per-class report and macro-F1 → `results/results.json`
- `run_zero_day.py`: for each attack class hidden from training, the share detected by ML only vs ML + anomaly, and the false-alarm rate on normal traffic → `results/zero_day.json`

Drop `--max-rows-per-file` for the full dataset (needs a lot of RAM).

## Live system

```powershell
.venv\Scripts\python train.py --data data/CICIoT2023 --features live --out models/ids.joblib
.venv\Scripts\python dashboard.py
```

The live sensor and the attacks run in a VM lab; see [docs/lab.md](docs/lab.md). Telegram is optional: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

## Lightweight check

```powershell
docker build -t iot-ids .
docker run --rm --cpus=1 --memory=512m -v "${PWD}/models:/app/models" iot-ids benchmark.py
```

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

Tests use synthetic data, so they run without the dataset. CI also checks the Suricata rules load.

## Known limits

- The live features (`ids/features_live.py`) follow the CICIoT2023 paper's descriptions, not its extractor code. Compare live values with dataset rows (docs/lab.md, step 5) before trusting live accuracy.
- Explanations for ML alerts map SHAP values on PCA components back to the original features, which is an approximation.
- The sensor decides one window at a time; heavy floods can outpace it (Suricata still catches them).
