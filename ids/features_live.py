"""Turn a window of packets from one source IP into CICIoT2023-style feature values.

CICIoT2023 rows are averages over small windows of packets, so we do the same here.
shortcut: these follow the CICIoT2023 paper's feature descriptions, not its extractor code;
compare a live capture against real CSV rows before trusting live accuracy.
"""
import numpy as np

PORTS = {"HTTP": {80, 8080}, "HTTPS": {443}, "DNS": {53}, "Telnet": {23}, "SMTP": {25},
         "SSH": {22}, "IRC": {6667}, "DHCP": {67, 68}}
FLAGS = {"fin": 0x01, "syn": 0x02, "rst": 0x04, "psh": 0x08, "ack": 0x10, "ece": 0x40, "cwr": 0x80}
PROTOS = {"TCP": 6, "UDP": 17, "ICMP": 1}

LIVE_FEATURES = (["Header_Length", "Protocol Type", "Duration", "Rate"]
                 + [f"{f}_flag_number" for f in FLAGS] + list(PORTS) + list(PROTOS) + ["ARP"]
                 + ["Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "Number"])


def window_features(pkts):
    """pkts: list of dicts with ts, length, proto, flags, sport, dport, ttl, header_len, arp."""
    get = lambda k: np.array([p[k] for p in pkts], dtype=float)
    ts, length, flags = get("ts"), get("length"), get("flags").astype(int)
    ports = [{p["sport"], p["dport"]} for p in pkts]
    duration = ts.max() - ts.min()
    values = {
        "Header_Length": get("header_len").mean(),
        "Protocol Type": get("proto").mean(),
        "Duration": get("ttl").mean(),  # CICIoT2023 calls TTL "Duration"
        "Rate": len(pkts) / max(duration, 1e-3),
        **{f"{f}_flag_number": ((flags & bit) != 0).mean() for f, bit in FLAGS.items()},
        **{name: np.mean([bool(p & s) for p in ports]) for name, s in PORTS.items()},
        **{name: (get("proto") == num).mean() for name, num in PROTOS.items()},
        "ARP": get("arp").mean(),
        "Tot sum": length.sum(), "Min": length.min(), "Max": length.max(), "AVG": length.mean(),
        "Std": length.std(), "Tot size": length.mean(), "Number": len(pkts),
    }
    return np.array([values[f] for f in LIVE_FEATURES], dtype=np.float32)
