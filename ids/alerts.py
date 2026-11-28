"""Write alerts to a JSON-lines file (read by the dashboard) and send them to Telegram."""
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path


class AlertSink:
    def __init__(self, path, cooldown=30, token=None, chat_id=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown = cooldown
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        self.last = {}
        self.lock = threading.Lock()  # called from the sniffer and the Suricata thread

    def emit(self, alert, now=None):
        """Record an alert. Repeats of the same (source, label) within `cooldown` seconds are dropped."""
        now = time.time() if now is None else now
        key = (alert["src_ip"], alert["label"])
        with self.lock:
            if now - self.last.get(key, float("-inf")) < self.cooldown:
                return False
            self.last[key] = now
            alert = {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), **alert}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(alert) + "\n")
        if self.token and self.chat_id:
            threading.Thread(target=self._telegram, args=(alert,), daemon=True).start()
        return True

    def _telegram(self, a):
        text = f"ALERT: {a['label']} from {a['src_ip']}\nLayer: {a['layer']}\nWhy: {a['reason']}\nTime: {a['time']}"
        data = urllib.parse.urlencode({"chat_id": self.chat_id, "text": text}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{self.token}/sendMessage", data=data, timeout=5)
        except OSError as e:
            print(f"Telegram send failed: {e}")  # never stop the sensor over a failed message
