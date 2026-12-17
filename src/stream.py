"""MJPEG live view served from the Pi:  http://<pi-ip>:8001  (shows annotated camera feed + recent events)."""
import threading, time, csv, html
import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from config import EVENTS_CSV, ATTENDANCE_CSV

_lock = threading.Lock()
_jpeg = b""

def update(frame):
    global _jpeg
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if ok:
        with _lock:
            _jpeg = buf.tobytes()

def _tail(path, n=8):
    if not path.exists():
        return "<i>none yet</i>"
    rows = list(csv.reader(open(path, encoding="utf-8")))[1:][-n:][::-1]
    return "<br>".join(html.escape(" | ".join(r[:3])) for r in rows) or "<i>none yet</i>"

PAGE = """<!doctype html><meta charset=utf-8><title>Live - AI Security</title>
<style>body{margin:0;background:#0f172a;color:#e2e8f0;font-family:system-ui;display:flex;gap:16px;padding:16px}
img{width:960px;max-width:62vw;border-radius:8px}div.p{flex:1;font-size:13px}h3{margin:6px 0}</style>
<img src="/video"><div class=p><h3>Attendance</h3><div id=a></div><h3>Events / alerts</h3><div id=e></div></div>
<script>async function r(){const j=await (await fetch('/info')).json();a.innerHTML=j.a;e.innerHTML=j.e}setInterval(r,2000);r()</script>"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/video":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    with _lock:
                        j = _jpeg
                    if j:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError):
                return
        elif self.path == "/info":
            import json
            b = json.dumps({"a": _tail(ATTENDANCE_CSV), "e": _tail(EVENTS_CSV)}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
        else:
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE.encode())
    def log_message(self, *a): pass

def start(port=8001):
    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[stream] live view on http://0.0.0.0:{port}")
