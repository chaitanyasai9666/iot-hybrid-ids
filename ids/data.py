"""Load CICIoT2023 CSVs and group the 34 attack labels into 8 classes (as in the base paper)."""
from pathlib import Path

import numpy as np
import pandas as pd

WEB = {"BrowserHijacking", "Backdoor_Malware", "XSS", "Uploading_Attack", "SqlInjection", "CommandInjection"}
SPOOFING = {"DNS_Spoofing", "MITM-ArpSpoofing"}


def to_class(label: str) -> str:
    """Map one CICIoT2023 label (34 kinds) to one of 8 classes."""
    if label == "BenignTraffic":
        return "Benign"
    if label.startswith("DDoS-"):
        return "DDoS"
    if label.startswith("DoS-"):
        return "DoS"
    if label.startswith("Mirai-"):
        return "Mirai"
    if label.startswith("Recon-") or label == "VulnerabilityScan":
        return "Recon"
    if label in SPOOFING:
        return "Spoofing"
    if label in WEB:
        return "Web"
    if label == "DictionaryBruteForce":
        return "BruteForce"
    raise ValueError(f"Unknown CICIoT2023 label: {label}")


def load_csvs(folder, max_rows_per_file=None) -> pd.DataFrame:
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}. Download CICIoT2023 first (see README).")
    return pd.concat((pd.read_csv(f, nrows=max_rows_per_file) for f in files), ignore_index=True)


def clean(df: pd.DataFrame, columns=None):
    """Drop bad rows, return numeric features X and 8-class labels y.

    columns: use exactly these features in this order (needed for the live sensor).
    """
    label_col = next(c for c in df.columns if c.lower() == "label")
    if columns is not None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Dataset is missing live features: {missing}")
        df = df[list(columns) + [label_col]]
    df = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()
    y = df[label_col].map(to_class).to_numpy()
    X = df.drop(columns=[label_col])
    if columns is None:
        X = X.select_dtypes("number")
        # Constant columns carry no information.
        X = X.loc[:, X.nunique() > 1]
    return X.to_numpy(dtype=np.float32), y, list(X.columns)
