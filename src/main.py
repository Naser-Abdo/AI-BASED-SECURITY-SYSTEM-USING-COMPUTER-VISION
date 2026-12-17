"""AI-Based Security System - main loop (headless-friendly).
Flow: camera -> face recognition -> tracker (smoothing) -> unknown? alert : PPE check -> attendance / safety alert."""
import argparse, time
import cv2
from config import *
from camera import Camera
from face_module import FaceRecognizer
from ppe_module import PPEDetector
from attendance import Attendance, log_event
from notifier import save_snapshot, send_alert
from tracker import Tracker
from activity_module import ActivityMonitor
import stream

COLORS = {"known": (0, 200, 0), "verifying": (0, 165, 255), "unknown": (0, 0, 255)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="show preview window (needs a display)")
    ap.add_argument("--stream", action="store_true", help="serve live annotated video on port 8001")
    ap.add_argument("--max-seconds", type=int, default=0, help="stop after N seconds (testing)")
    args = ap.parse_args()

    cam, faces, ppe, att, tracker = Camera(), FaceRecognizer(), PPEDetector(), Attendance(), Tracker()
    activity = ActivityMonitor() if ACTIVITY_ENABLED else None
    last_unknown = 0
    ppe_seen = {}      # name -> last time seen
    ppe_alerted = set()  # people already alerted this visit
    frame_i, results, t0, fps_n = 0, [], time.time(), 0
    ppe_state = "PPE: off"
    if args.stream:
        stream.start()
    print("[system] running - Ctrl+C to stop")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                continue
            frame_i += 1
            if frame_i % PROCESS_EVERY_N == 0:
                now_t = time.time()
                results = tracker.update(faces.recognize(frame), now_t)
                for n in [n for n in ppe_alerted if now_t - ppe_seen.get(n, 0) > PPE_REARM_S]:
                    ppe_alerted.discard(n)   # left long enough: re-arm
                fps_n += 1
                if not any(st == "known" for _, _, st in results):
                    ppe_state = "PPE: -"       # nobody recognised: clear stale status
                for name, box, status in results:
                    if status == "unknown":
                        if now_t - last_unknown > UNKNOWN_COOLDOWN_S:
                            last_unknown = now_t
                            img = save_snapshot(frame, "unknown")
                            log_event("unauthorized_person", "unknown face (confirmed)", img.name)
                            send_alert("Unauthorized person detected", img)
                    elif status == "known":
                        ppe_seen[name] = now_t
                        ok, missing = True, set()
                        if ppe.enabled:
                            ok, missing, _ = ppe.check(frame)
                            ppe_state = "PPE OK" if ok else "PPE missing: " + ", ".join(sorted(missing))
                        if ok:
                            if att.mark(name, True):
                                log_event("attendance", name)
                                print(f"[attendance] {name}")
                        elif name not in ppe_alerted:      # one alert per person per visit
                            ppe_alerted.add(name)
                            img = save_snapshot(frame, "ppe")
                            log_event("ppe_violation", f"{name} missing {sorted(missing)}", img.name)
                            send_alert(f"PPE violation: {name} missing {', '.join(sorted(missing))}", img)
                            att.mark(name, False)
            if activity and frame_i % PROCESS_EVERY_N == 0:
                evs = activity.update(frame, time.time()) + activity.covered_faces(results, frame, time.time())
                for kind, text in evs:
                    img = save_snapshot(frame, kind)
                    log_event(f"{kind}_alert", text, img.name)
                    send_alert(("FALL ALERT: " if kind == "fall" else "Security alert: ") + text, img)
            if args.show or args.stream:
                if activity:
                    for (x1, y1, x2, y2), label, col in activity.view:
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                        cv2.putText(frame, label, (int(x1), int(y2) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                for name, (t, r, b, l), status in results:
                    col = COLORS[status]
                    cv2.rectangle(frame, (l, t), (r, b), col, 2)
                    cv2.putText(frame, name, (l, max(t - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
                col = (0, 0, 255) if ppe_state.startswith("PPE missing") else (0, 200, 0)
                cv2.putText(frame, ppe_state, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            if args.stream:
                stream.update(frame)
            if args.show:
                cv2.imshow("Security", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        el = time.time() - t0
        print(f"[system] stopped; recognition rate {fps_n / el:.2f}/s over {el:.0f}s")
        cam.close()

if __name__ == "__main__":
    main()
