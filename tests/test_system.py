import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import joblib
import numpy as np
import pytest

from benchmark import benchmark
from dashboard import make_handler
from ids.alerts import AlertSink
from ids.detector import UNKNOWN, decide, explain, is_anomaly, predict, train_bundle
from ids.features_live import LIVE_FEATURES, window_features
from ids.suricata import parse_alerts
from run_zero_day import zero_day
from tests.test_pipeline import synthetic


@pytest.fixture(scope="module")
def data():
    return synthetic(n=8000)


@pytest.fixture(scope="module")
def bundle(data):
    X, y = data
    return train_bundle(X, y, [f"feat{i}" for i in range(X.shape[1])], ratio=0.2, min_per_class=50)


def test_detector_predicts_and_flags_attacks(data, bundle):
    X, y = data
    assert (predict(bundle, X[:2000]) == y[:2000]).mean() > 0.6
    alerts = decide(bundle, X[:200], [f"10.0.0.{i % 250}" for i in range(200)])
    assert alerts and all(a["layer"] in ("ml", "anomaly") and a["reason"] for a in alerts)


def test_explain_names_three_real_features(data, bundle):
    X, y = data
    i = int(np.flatnonzero(y == "DDoS")[0])
    for label in ("DDoS", UNKNOWN):
        parts = explain(bundle, X[i], label).split(", ")
        assert len(parts) == 3 and all(p.startswith("feat") for p in parts)


def test_anomaly_layer_flags_unseen_class_more_than_benign(data):
    X, y = data
    b = train_bundle(X[y != "Mirai"], y[y != "Mirai"], ratio=0.2, min_per_class=50)
    assert is_anomaly(b, X[y == "Mirai"]).mean() > is_anomaly(b, X[y == "Benign"]).mean()


def test_zero_day_experiment_runs(data):
    X, y = data
    res = zero_day(X[:4000], y[:4000], ratio=0.2, min_per_class=30)
    assert len(res) == 7
    assert all(r["detected_ml_plus_anomaly"] >= r["detected_ml_only"] for r in res.values())


def pkt(ts, flags=0x02, proto=6, dport=80, length=60):
    return dict(ts=ts, length=length, proto=proto, flags=flags, sport=40000, dport=dport, ttl=64,
                header_len=40, arp=0)


def test_window_features_for_syn_flood():
    f = dict(zip(LIVE_FEATURES, window_features([pkt(i * 0.001) for i in range(10)])))
    assert f["syn_flag_number"] == 1 and f["ack_flag_number"] == 0
    assert f["TCP"] == 1 and f["UDP"] == 0 and f["HTTP"] == 1
    assert f["Number"] == 10 and f["Tot sum"] == 600 and f["Std"] == 0
    assert f["Rate"] == pytest.approx(10 / 0.009)


def test_parse_suricata_alerts_skips_other_events_and_bad_lines():
    lines = [
        json.dumps({"event_type": "flow", "src_ip": "1.1.1.1"}),
        "not json",
        json.dumps({"event_type": "alert", "src_ip": "192.168.56.10",
                    "alert": {"signature": "IoT-IDS DoS SYN flood", "signature_id": 9000010,
                              "category": "Attempted Denial of Service"}}),
    ]
    alerts = list(parse_alerts(lines))
    assert alerts == [{"src_ip": "192.168.56.10", "layer": "rules", "label": "IoT-IDS DoS SYN flood",
                       "reason": "Suricata rule 9000010: Attempted Denial of Service"}]


def test_alert_sink_cooldown_and_file(tmp_path):
    sink = AlertSink(tmp_path / "a.jsonl", cooldown=30, token="", chat_id="")
    a = {"src_ip": "1.2.3.4", "layer": "ml", "label": "DoS", "reason": "x"}
    assert sink.emit(a, now=100) and not sink.emit(a, now=110) and sink.emit(a, now=131)
    assert sink.emit({**a, "label": "Recon"}, now=111)
    assert len((tmp_path / "a.jsonl").read_text().splitlines()) == 3


def test_dashboard_serves_page_and_alerts(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"src_ip": "1.2.3.4", "layer": "ml", "label": "DoS", "reason": "x"}) + "\n{partial")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert "IoT Hybrid IDS" in urllib.request.urlopen(base + "/").read().decode()
        assert json.loads(urllib.request.urlopen(base + "/alerts.json").read())[0]["label"] == "DoS"
    finally:
        server.shutdown()


def test_benchmark_reports_numbers(tmp_path, bundle):
    path = tmp_path / "ids.joblib"
    joblib.dump(bundle, path)
    r = benchmark(path, rows=100)
    assert r["model_size_kb"] > 0 and r["latency_ms_avg"] > 0 and r["throughput_windows_per_s"] > 0
