import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from ids.data import clean, to_class
from ids.reduce import class_aware_budgets, kmeans_reduce, uniform_budgets
from run_experiment import evaluate

ALL_LABELS = [
    "DDoS-RSTFINFlood", "DDoS-PSHACK_Flood", "DDoS-SYN_Flood", "DDoS-UDP_Flood", "DDoS-TCP_Flood",
    "DDoS-ICMP_Flood", "DDoS-SynonymousIP_Flood", "DDoS-ACK_Fragmentation", "DDoS-UDP_Fragmentation",
    "DDoS-ICMP_Fragmentation", "DDoS-SlowLoris", "DDoS-HTTP_Flood", "DoS-UDP_Flood", "DoS-SYN_Flood",
    "DoS-TCP_Flood", "DoS-HTTP_Flood", "Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain",
    "Recon-PingSweep", "Recon-OSScan", "Recon-PortScan", "VulnerabilityScan", "Recon-HostDiscovery",
    "DNS_Spoofing", "MITM-ArpSpoofing", "BenignTraffic", "BrowserHijacking", "Backdoor_Malware", "XSS",
    "Uploading_Attack", "SqlInjection", "CommandInjection", "DictionaryBruteForce",
]
CLASSES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]


def synthetic(n=6000, seed=0):
    # Imbalanced like CICIoT2023: DDoS huge, Web/BruteForce rare.
    weights = [0.10, 0.55, 0.15, 0.10, 0.04, 0.03, 0.02, 0.01]
    X, yi = make_classification(n_samples=n, n_features=39, n_informative=15, n_classes=8,
                                n_clusters_per_class=1, weights=weights, class_sep=2.0, random_state=seed)
    return X.astype(np.float32), np.array(CLASSES)[yi]


def test_all_34_labels_map_to_8_classes():
    assert len(ALL_LABELS) == 34
    assert {to_class(l) for l in ALL_LABELS} == set(CLASSES)


def test_clean_drops_bad_rows_and_constant_columns():
    df = pd.DataFrame({"a": [1.0, 2.0, np.inf, 4.0], "const": [5, 5, 5, 5],
                       "label": ["BenignTraffic", "XSS", "XSS", "DDoS-SYN_Flood"]})
    X, y, cols = clean(df)
    assert cols == ["a"] and len(X) == 3 and list(y) == ["Benign", "Web", "DDoS"]


def test_class_aware_gives_rare_classes_more_with_similar_total():
    _, y = synthetic()
    u, c = uniform_budgets(y, 0.1), class_aware_budgets(y, 0.1, min_per_class=30)
    assert c["BruteForce"] > u["BruteForce"] and c["DDoS"] < u["DDoS"]
    assert abs(sum(c.values()) - sum(u.values())) <= 0.2 * sum(u.values())
    counts = dict(zip(*np.unique(y, return_counts=True)))
    assert all(c[k] <= counts[k] for k in c)


def test_kmeans_reduce_keeps_about_budget_per_class():
    X, y = synthetic()
    budgets = uniform_budgets(y, 0.1)
    keep = kmeans_reduce(X, y, budgets)
    for cls, k in budgets.items():
        kept = np.sum(y[keep] == cls)
        assert 0.5 * k <= kept <= k


def test_end_to_end_runs_and_learns():
    X, y = synthetic(n=8000)
    res = evaluate(X, y, ratio=0.2, n_clients=3, min_per_class=50)
    assert len(res) == 4
    assert all(r["macro_f1"] > 0.4 for r in res.values())
