"""Lightweight face tracker: smooths identity over time so one bad frame never triggers an alert."""
import time
from config import UNKNOWN_CONFIRM_S, STICKY_S, FACE_TOLERANCE, UNCERTAIN_MAX

class Tracker:
    def __init__(self):
        self.tracks = []

    @staticmethod
    def _c(box):
        t, r, b, l = box
        return ((l + r) / 2, (t + b) / 2, max(r - l, b - t))

    def update(self, detections, now=None):
        """detections: [(name, box, dist)] -> [(label, box, status)]
        status: 'known' | 'verifying' (unknown, not yet confirmed) | 'unknown' (confirmed)."""
        now = now or time.time()
        used, out = set(), []
        for name, box, dist in detections:
            cx, cy, sz = self._c(box)
            best, bd = None, 1e9
            for i, tr in enumerate(self.tracks):
                if i in used:
                    continue
                d = ((tr["cx"] - cx) ** 2 + (tr["cy"] - cy) ** 2) ** 0.5
                if d < bd and d < max(sz, tr["sz"]) * 1.2:
                    best, bd = i, d
            if best is None:
                self.tracks.append({"cx": cx, "cy": cy, "sz": sz, "name": None, "last_known": 0,
                                    "unknown_since": None, "seen": now})
                best = len(self.tracks) - 1
            tr = self.tracks[best]
            used.add(best)
            tr.update(cx=cx, cy=cy, sz=sz, seen=now)
            if name != "Unknown":
                tr["name"], tr["last_known"], tr["unknown_since"] = name, now, None
                out.append((name, box, "known"))
            elif tr["name"] and now - tr["last_known"] < STICKY_S:
                out.append((tr["name"], box, "known"))          # brief failure: keep identity
            elif dist <= UNCERTAIN_MAX and dist > FACE_TOLERANCE:
                tr["unknown_since"] = None                       # uncertain: no alert
                out.append(("Checking...", box, "verifying"))
            else:
                tr["unknown_since"] = tr["unknown_since"] or now
                ok = now - tr["unknown_since"] >= UNKNOWN_CONFIRM_S
                out.append(("Unknown", box, "unknown" if ok else "verifying"))
        self.tracks = [t for i, t in enumerate(self.tracks) if i in used or now - t["seen"] < 3]
        return out
