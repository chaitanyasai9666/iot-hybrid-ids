"""Live sensor: sniff packets, run Suricata (layer 1) + ML and anomaly (layer 2), raise alerts.

Run on the IDS VM as root (Linux) or as admin with Npcap installed (Windows):
    sudo python live_ids.py --model models/ids.joblib --iface eth0 --eve /var/log/suricata/eve.json
"""
import argparse
import threading
import time
from collections import defaultdict

import joblib

from ids.alerts import AlertSink
from ids.detector import decide
from ids.features_live import LIVE_FEATURES, window_features
from ids.suricata import follow, parse_alerts


def packet_record(pkt):
    """scapy packet -> (source IP, packet dict) or None for packets we don't model."""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.l2 import ARP

    if ARP in pkt:
        return pkt[ARP].psrc, dict(ts=float(pkt.time), length=len(pkt), proto=0, flags=0, sport=0, dport=0,
                                   ttl=0, header_len=28, arp=1)
    if IP not in pkt:
        return None
    ip = pkt[IP]
    l4 = pkt[TCP] if TCP in pkt else pkt[UDP] if UDP in pkt else None
    l4_header = pkt[TCP].dataofs * 4 if TCP in pkt else 8 if UDP in pkt else 0
    return ip.src, dict(ts=float(pkt.time), length=len(pkt), proto=ip.proto,
                        flags=int(pkt[TCP].flags) if TCP in pkt else 0,
                        sport=getattr(l4, "sport", 0), dport=getattr(l4, "dport", 0),
                        ttl=ip.ttl, header_len=ip.ihl * 4 + l4_header, arp=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ids.joblib")
    p.add_argument("--iface", default=None, help="Network interface to sniff (default: scapy's default)")
    p.add_argument("--eve", default=None, help="Suricata eve.json path (layer 1); omit to run ML only")
    p.add_argument("--window", type=int, default=10, help="Packets per source IP per decision")
    p.add_argument("--alerts", default="results/alerts.jsonl")
    p.add_argument("--cooldown", type=float, default=30, help="Seconds before repeating the same alert")
    p.add_argument("--ignore", nargs="*", default=[], help="Source IPs to skip (gateway, this machine)")
    a = p.parse_args()

    bundle = joblib.load(a.model)
    if bundle["feature_names"] != LIVE_FEATURES:
        raise SystemExit("This model was not trained with --features live; retrain it for the live sensor.")
    sink = AlertSink(a.alerts, a.cooldown)
    rule_seen = {}  # source IP -> last time Suricata flagged it

    if a.eve:
        def watch_suricata():
            for alert in parse_alerts(follow(a.eve)):
                rule_seen[alert["src_ip"]] = time.time()
                sink.emit(alert)
        threading.Thread(target=watch_suricata, daemon=True).start()

    buffers = defaultdict(list)

    def on_packet(pkt):
        rec = packet_record(pkt)
        if rec is None or rec[0] in a.ignore:
            return
        ip, r = rec
        buffers[ip].append(r)
        if len(buffers[ip]) < a.window:
            return
        feats, buffers[ip] = window_features(buffers[ip]), []
        if time.time() - rule_seen.get(ip, 0) < a.cooldown:
            return  # layer 1 already caught this source; skip the slower ML layer
        # shortcut: one decision per window; batch windows if floods outpace the sensor.
        for alert in decide(bundle, feats[None], [ip]):
            sink.emit(alert)
            print(alert)

    from scapy.all import sniff
    print(f"Sniffing on {a.iface or 'default interface'}; alerts -> {a.alerts}")
    sniff(iface=a.iface, prn=on_packet, store=False)


if __name__ == "__main__":
    main()
