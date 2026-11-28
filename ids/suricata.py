"""Layer 1: read Suricata's eve.json alerts."""
import json
import time


def parse_alerts(lines):
    for line in lines:
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event_type") != "alert":
            continue
        a = e.get("alert", {})
        yield {"src_ip": e.get("src_ip"), "layer": "rules", "label": a.get("signature", "Known attack"),
               "reason": f"Suricata rule {a.get('signature_id')}: {a.get('category', '')}"}


def follow(path, poll=0.5):
    """Like `tail -f`: yield complete new lines as Suricata writes them."""
    with open(path, encoding="utf-8") as f:
        f.seek(0, 2)
        partial = ""
        while True:
            chunk = f.readline()
            if not chunk:
                time.sleep(poll)
                continue
            partial += chunk
            if partial.endswith("\n"):
                yield partial
                partial = ""
