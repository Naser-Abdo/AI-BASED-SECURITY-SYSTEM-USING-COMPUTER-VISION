"""CSV attendance + event log with per-person cooldown."""
import csv
import time
from datetime import datetime
from config import ATTENDANCE_CSV, EVENTS_CSV, ATTENDANCE_COOLDOWN_S

def _append(path, header, row):
    new = not path.exists()
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

class Attendance:
    def __init__(self):
        self.last = {}
    def mark(self, name, ppe_ok=True):
        t = time.time()
        if t - self.last.get(name, 0) < ATTENDANCE_COOLDOWN_S:
            return False
        self.last[name] = t
        _append(ATTENDANCE_CSV, ["timestamp", "name", "ppe_compliant"], [now(), name, ppe_ok])
        return True

def log_event(kind, detail="", image=""):
    _append(EVENTS_CSV, ["timestamp", "event", "detail", "image"], [now(), kind, detail, image])
