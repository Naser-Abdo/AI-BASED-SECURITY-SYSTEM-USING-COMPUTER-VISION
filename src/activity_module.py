"""Fall and possible-fight detection from YOLOv8-pose keypoints.
FALL : a person who was upright within the last few seconds is now lying (torso far from vertical or box wider
       than tall) and stays lying for FALL_CONFIRM_S.
FIGHT: heuristic only - two people close together whose arms both move very fast for FIGHT_CONFIRM_S.
       Reported as 'possible fight' (can false-alarm on sports / hugging and can miss real fights)."""
import math
import time
from collections import deque
import numpy as np
from config import (FIGHT_ENABLED, MASK_ENABLED, MASK_CONFIRM_S, POSE_MODEL, POSE_IMGSZ, FALL_CONFIRM_S, FALL_ANGLE_DEG, FIGHT_SPEED, FIGHT_CONFIRM_S,
                    ACTIVITY_COOLDOWN_S)

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
KP_MIN = 0.35

class _Track:
    def __init__(self, tid, cx, cy, size, now):
        self.id, self.cx, self.cy, self.size, self.seen = tid, cx, cy, size, now
        self.hist = deque(maxlen=40)      # (t, lying, arm_pts, height)
        self.lying_since = None
        self.last_upright = 0
        self.fight_since = None
        self.noface_since = None

class ActivityMonitor:
    def __init__(self):
        from ultralytics import YOLO
        self.enabled = POSE_MODEL.exists()
        self.model = YOLO(str(POSE_MODEL)) if self.enabled else None
        self.tracks, self.next_id = [], 1
        self.last_alert = {}
        self.view = []          # [(box, label, colour)] for drawing
        self.debug = {}
        self.persons = []      # [(track, box, facing_camera)] from the latest update
        print("[activity] pose model", "loaded" if self.enabled else "NOT FOUND - disabled")

    @staticmethod
    def _pt(kp, cf, i):
        return kp[i] if cf[i] >= KP_MIN else None

    def _lying(self, box, kp, cf):
        """Lying only judged when the body is clearly visible: >=9 keypoints, shoulders AND hips found.
        (A close-up torso with hidden hips must never count as a fall.)"""
        if int((cf >= KP_MIN).sum()) < 9:
            return False, False
        sh = [p for p in (self._pt(kp, cf, L_SH), self._pt(kp, cf, R_SH)) if p is not None]
        hp = [p for p in (self._pt(kp, cf, L_HIP), self._pt(kp, cf, R_HIP)) if p is not None]
        if not (sh and hp):
            return False, False
        s, p = np.mean(sh, axis=0), np.mean(hp, axis=0)
        ang = math.degrees(math.atan2(abs(s[0] - p[0]), abs(s[1] - p[1]) + 1e-6))
        return ang > FALL_ANGLE_DEG, True

    @staticmethod
    def _frontal(box, kp, cf):
        """True only for a (near-)frontal face: nose + both eyes clearly seen, nose roughly centred between the
        eyes (profile faces fail this), eyes reasonably far apart relative to the person's width."""
        if not all(cf[i] >= 0.6 for i in (0, 1, 2)):
            return False
        nose, le, re = kp[0], kp[1], kp[2]
        eye_d = abs(le[0] - re[0])
        if eye_d < 0.10 * (box[2] - box[0]):
            return False
        return abs(nose[0] - (le[0] + re[0]) / 2) < 0.35 * eye_d

    def _arm_pts(self, kp, cf):
        pts = []
        for i in (L_EL, R_EL, L_WR, R_WR):
            pts.append(kp[i] if cf[i] >= KP_MIN else (np.nan, np.nan))
        return np.array(pts)

    def _match(self, cx, cy, size, used, now):
        best, bd = None, 1e9
        for t in self.tracks:
            if t.id in used:
                continue
            d = math.hypot(t.cx - cx, t.cy - cy)
            if d < bd and d < max(size, t.size) * 0.8:
                best, bd = t, d
        if best is None:
            best = _Track(self.next_id, cx, cy, size, now); self.next_id += 1
            self.tracks.append(best)
        return best

    def update(self, frame, now=None):
        """Return list of events: [('fall'|'fight', description)]; self.view holds boxes to draw."""
        now = now or time.time()
        self.view, events, self.persons = [], [], []
        if not self.enabled:
            return events
        r = self.model.predict(frame, imgsz=POSE_IMGSZ, conf=0.4, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            self.tracks = [t for t in self.tracks if now - t.seen < 3]
            return events
        boxes = r.boxes.xyxy.cpu().numpy()
        kps = r.keypoints.xy.cpu().numpy()
        cfs = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kps.shape[:2])
        used, cur = set(), []
        for box, kp, cf in zip(boxes, kps, cfs):
            x1, y1, x2, y2 = box
            cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
            t = self._match(cx, cy, size, used, now); used.add(t.id)
            t.cx, t.cy, t.size, t.seen = cx, cy, size, now
            lying, torso_ok = self._lying(box, kp, cf)
            t.hist.append((now, lying, self._arm_pts(kp, cf), max(y2 - y1, 1.0)))
            if not lying:
                t.last_upright, t.lying_since = now, None
            elif t.lying_since is None:
                t.lying_since = now
            cur.append((t, box, lying))
            facing = self._frontal(box, kp, cf)
            self.persons.append((t, box, facing))
            # FALL
            colour, label = (0, 200, 0), f"person {t.id}"
            if lying:
                colour, label = (0, 165, 255), f"person {t.id}: lying"
                if (t.lying_since and now - t.lying_since >= FALL_CONFIRM_S and now - t.last_upright < 6
                        and now - self.last_alert.get(("fall", t.id), 0) > ACTIVITY_COOLDOWN_S):
                    self.last_alert[("fall", t.id)] = now
                    colour, label = (0, 0, 255), f"person {t.id}: FALL"
                    events.append(("fall", f"Possible fall: person {t.id} lying on the ground"))
            self.view.append((box, label, colour))
        # FIGHT heuristic
        speeds = {}
        for t, box, _ in cur:
            h = list(t.hist)
            win = [x for x in h if now - x[0] <= 1.0]
            if len(win) >= 2:
                sp = []
                for (t0, _, a0, h0), (t1, _, a1, h1) in zip(win[:-1], win[1:]):
                    d = np.linalg.norm(a1 - a0, axis=1)
                    d = d[~np.isnan(d)]
                    if len(d) and t1 > t0:
                        sp.append(d.mean() / ((h0 + h1) / 2) / (t1 - t0))
                speeds[t.id] = float(np.mean(sp)) if sp else 0.0
        self.debug = {"n": len(cur), "speeds": {k: round(v, 2) for k, v in speeds.items()}, "close": False}
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                (ta, ba, _), (tb, bb, _) = cur[i], cur[j]
                close = math.hypot(ta.cx - tb.cx, ta.cy - tb.cy) < 1.3 * (ba[2] - ba[0] + bb[2] - bb[0]) / 2
                self.debug["close"] = self.debug["close"] or bool(close)
                hot = speeds.get(ta.id, 0) > FIGHT_SPEED and speeds.get(tb.id, 0) > FIGHT_SPEED
                key = ("fight", min(ta.id, tb.id), max(ta.id, tb.id))
                if close and hot and FIGHT_ENABLED:
                    ta.fight_since = ta.fight_since or now
                    if (now - ta.fight_since >= FIGHT_CONFIRM_S and now - self.last_alert.get("fight", 0) > ACTIVITY_COOLDOWN_S):
                        self.last_alert["fight"] = now
                        events.append(("fight", f"Possible fight: persons {ta.id} and {tb.id}"))
                        self.view.append((ba, "POSSIBLE FIGHT", (0, 0, 255)))
                else:
                    ta.fight_since = None
        self.tracks = [t for t in self.tracks if now - t.seen < 3]
        return events

    def covered_faces(self, face_boxes, frame, now=None):
        """People who face the camera (eyes+nose found by pose) but have NO face found by the face detector
        for MASK_CONFIRM_S -> 'face covered / masked person'. face_boxes: [(name, (t,r,b,l), status)]."""
        import cv2, face_recognition
        now = now or time.time()
        events = []
        if not MASK_ENABLED:
            return events
        H = frame.shape[0]
        for t, box, facing in self.persons:
            x1, y1, x2, y2 = [int(v) for v in box]
            if not facing or (y2 - y1) < 0.30 * H:
                t.noface_since = None
                continue
            head_bottom = y1 + 0.5 * (y2 - y1)
            has_face = any(x1 <= (l + r) / 2 <= x2 and y1 <= (tp + b) / 2 <= head_bottom
                           for _, (tp, r, b, l), _ in face_boxes)
            if has_face:
                t.noface_since = None
                continue
            t.noface_since = t.noface_since or now
            self.view.append((box, f"person {t.id}: no face visible", (0, 165, 255)))
            if now - t.noface_since >= MASK_CONFIRM_S and now - self.last_alert.get(("mask", t.id), 0) > ACTIVITY_COOLDOWN_S:
                # final verification on THIS frame (the one that will be sent): strong detectors on the head area
                pad = int(0.15 * (x2 - x1))
                hy2 = int(head_bottom + 0.15 * (y2 - y1))
                head = frame[max(y1 - pad, 0):hy2, max(x1 - pad, 0):min(x2 + pad, frame.shape[1])]
                rgb = cv2.cvtColor(head, cv2.COLOR_BGR2RGB) if head.size else None
                if rgb is not None and (face_recognition.face_locations(rgb, 2)
                                        or face_recognition.face_locations(rgb, 1, model="cnn")):
                    t.noface_since = None          # a face IS there: cancel, no alert
                    continue
                self.last_alert[("mask", t.id)] = now
                events.append(("masked", f"Person with covered face / mask detected (person {t.id})"))
        return events
