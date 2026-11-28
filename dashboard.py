"""Dashboard: shows live alerts and why each one was raised.

    python dashboard.py --alerts results/alerts.jsonl    then open http://127.0.0.1:8000
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>IoT Hybrid IDS</title>
<style>
 body{font-family:system-ui,sans-serif;margin:24px;background:#f6f7f9;color:#1b1f24}
 h1{font-size:20px;margin:0 0 16px}
 .cards{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}
 .card{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:12px 16px;min-width:120px}
 .card b{display:block;font-size:24px}
 table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dde1e6}
 th,td{text-align:left;padding:8px;border-bottom:1px solid #eef0f3;font-size:14px;vertical-align:top}
 th{background:#eef0f3}
 .rules{color:#0b5cad}.ml{color:#9a3412}.anomaly{color:#7e22ce}
</style></head><body>
<h1>IoT Hybrid IDS: live alerts</h1>
<div class="cards" id="cards"></div>
<table><thead><tr><th>Time</th><th>Source IP</th><th>Layer</th><th>Attack</th><th>Why it was flagged</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
function cell(tr, text, cls){const td=document.createElement('td');td.textContent=text;if(cls)td.className=cls;tr.appendChild(td);}
async function refresh(){
  const alerts = await (await fetch('/alerts.json')).json();
  const counts = {Total: alerts.length, Rules: 0, ML: 0, Anomaly: 0};
  for (const a of alerts) counts[{rules:'Rules', ml:'ML', anomaly:'Anomaly'}[a.layer]]++;
  const cards = document.getElementById('cards'); cards.replaceChildren();
  for (const [k,v] of Object.entries(counts)){const d=document.createElement('div');d.className='card';
    const b=document.createElement('b');b.textContent=v;d.append(b, k);cards.appendChild(d);}
  const rows = document.getElementById('rows'); rows.replaceChildren();
  for (const a of alerts.slice().reverse()){const tr=document.createElement('tr');
    cell(tr,a.time);cell(tr,a.src_ip);cell(tr,a.layer,a.layer);cell(tr,a.label);cell(tr,a.reason);rows.appendChild(tr);}
}
refresh(); setInterval(refresh, 2000);
</script></body></html>"""


def read_alerts(path, last=500):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    # shortcut: rereads the whole file each refresh; rotate alerts.jsonl if it grows large.
    for line in p.read_text(encoding="utf-8").splitlines()[-last:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # line still being written
    return out


def make_handler(alerts_path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/alerts.json":
                body, ctype = json.dumps(read_alerts(alerts_path)).encode(), "application/json"
            elif self.path == "/":
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--alerts", default="results/alerts.jsonl")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    print(f"Dashboard at http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), make_handler(a.alerts)).serve_forever()


if __name__ == "__main__":
    main()
