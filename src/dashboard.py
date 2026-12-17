"""Tiny web dashboard (no extra dependencies): attendance, events, latest alert photos.
Run:  python src/dashboard.py   then open  http://<pi-ip>:8000"""
import csv, html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from config import ATTENDANCE_CSV, EVENTS_CSV, CAPTURES

def table(path, limit=30):
    if not path.exists():
        return "<p>No records yet.</p>"
    rows = list(csv.reader(open(path, encoding="utf-8")))
    head, body = rows[0], rows[1:][-limit:][::-1]
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body)
    return f"<table><tr>{th}</tr>{tr}</table>"

def page():
    imgs = sorted(CAPTURES.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[:6] if CAPTURES.exists() else []
    gal = "".join(f'<figure><img src="/img/{p.name}"><figcaption>{p.name}</figcaption></figure>' for p in imgs)
    return f"""<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=5>
<title>AI Security Dashboard</title>
<style>body{{font-family:system-ui;margin:24px;background:#0f172a;color:#e2e8f0}}
table{{border-collapse:collapse;width:100%;margin-bottom:24px}}td,th{{border:1px solid #334155;padding:6px 10px;text-align:left}}
th{{background:#1e293b}}figure{{display:inline-block;margin:6px}}img{{width:260px;border-radius:6px}}figcaption{{font-size:11px}}</style>
<h1>AI-Based Security System</h1><h2>Attendance</h2>{table(ATTENDANCE_CSV)}
<h2>Events &amp; alerts</h2>{table(EVENTS_CSV)}<h2>Latest snapshots</h2>{gal or '<p>None yet.</p>'}"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/img/"):
            p = CAPTURES / self.path[5:].split("/")[-1]
            if p.exists() and p.suffix == ".jpg":
                self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.end_headers()
                self.wfile.write(p.read_bytes()); return
            self.send_error(404); return
        body = page().encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass

if __name__ == "__main__":
    print("Dashboard on http://0.0.0.0:8000")
    ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
