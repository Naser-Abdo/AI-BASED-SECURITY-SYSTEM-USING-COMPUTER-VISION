"""Evaluation harness (run on the Pi with the live system stopped - it needs the camera).
  python evaluate.py perf   [seconds]                  speed / CPU / temperature
  python evaluate.py recog  <label> <expected> [n]     expected = person name or 'unknown'
  python evaluate.py ppe    <label> <expected> [n]     expected = ok | no_helmet | no_vest | none
Results are appended to ../logs/eval/results.jsonl and printed."""
import sys, time, json, os, statistics as st
import cv2
from config import LOGS
from camera import Camera
import stream
_STREAMING = False

def show(frame, text, boxes=()):
    """Publish an annotated frame to the live page (http://<pi>:8001)."""
    global _STREAMING
    if not _STREAMING:
        stream.start(); _STREAMING = True
    img = frame.copy()
    for name, (t, r, b, l) in boxes:
        col = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(img, (l, t), (r, b), col, 2)
        cv2.putText(img, name, (l, max(t - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    stream.update(img)

OUT = LOGS / "eval"; OUT.mkdir(exist_ok=True)

def save(rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(OUT / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))

def temp():
    try: return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception: return None

def cpu_times():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]

def ms(x): return round(statistics_mean(x) * 1000, 1)
def statistics_mean(x): return sum(x) / len(x) if x else 0

def grab(cam, n, pause=0.2):
    for _ in range(n):
        yield cam.read(); time.sleep(pause)

def perf(seconds=60):
    from face_module import FaceRecognizer
    from ppe_module import PPEDetector
    fr, ppe, cam = FaceRecognizer(), PPEDetector(), Camera(); time.sleep(2)
    t_cap, t_face, t_ppe, loops = [], [], [], 0
    temp0, (tot0, idle0) = temp(), cpu_times(); t_end = time.time() + seconds; t0 = time.time()
    while time.time() < t_end:
        a = time.time(); f = cam.read(); b = time.time()
        res = fr.recognize(f); c = time.time()
        if loops % 3 == 0: show(f, f"PERFORMANCE TEST {int(time.time() - t0)}s/{seconds}s", [(nm, bx) for nm, bx, *_ in res])
        if ppe.enabled: ppe.check(f)
        d = time.time()
        t_cap.append(b - a); t_face.append(c - b); t_ppe.append(d - c); loops += 1
    el = time.time() - t0; tot1, idle1 = cpu_times()
    cam.close()
    save({"test": "performance", "seconds": round(el), "pipeline_fps_face+ppe": round(loops / el, 2),
          "capture_ms": ms(t_cap), "face_recognition_ms": ms(t_face), "ppe_ms": ms(t_ppe),
          "cpu_util_pct": round(100 * (1 - (idle1 - idle0) / (tot1 - tot0)), 1),
          "temp_start_c": temp0, "temp_end_c": temp(), "model": "yolov8n-ppe imgsz480 + dlib hog"})

def recog(label, expected, n=100):
    from face_module import FaceRecognizer
    import face_recognition, numpy as np
    (OUT / 'frames').mkdir(exist_ok=True); saved_wrong = 0
    fr, cam = FaceRecognizer(), Camera(); time.sleep(2)
    c = dict(frames=0, no_face=0, multi_face_skipped=0, correct=0, wrong_name=0, unknown=0)
    for f in grab(cam, n, 0.15):
        c["frames"] += 1
        res = fr.recognize(f)
        show(f, f"TEST {label}: frame {c['frames']}/{n}", [(nm, bx) for nm, bx, *_ in res])
        if not res: c["no_face"] += 1; continue
        if len(res) > 1: c["multi_face_skipped"] += 1; continue   # only score frames with exactly one face
        name = res[0][0]
        if expected == 'unknown' and name != 'Unknown' and saved_wrong < 4:   # keep evidence to inspect by eye
            nm, (t, r, b, l), *_ = res[0]
            ev = f.copy(); cv2.rectangle(ev, (l, t), (r, b), (0, 0, 255), 3)
            cv2.putText(ev, f'named {nm} dist={res[0][2]:.2f}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imwrite(str(OUT / 'frames' / f'{label}_wrong{saved_wrong}.jpg'), ev); saved_wrong += 1
        if expected == "unknown":
            c["correct" if name == "Unknown" else "wrong_name"] += 1     # wrong_name = false accept
        else:
            c["correct" if name == expected else ("unknown" if name == "Unknown" else "wrong_name")] += 1
    cam.close()
    det = c["frames"] - c["no_face"] - c["multi_face_skipped"]
    save({"test": "recognition", "label": label, "expected": expected, **c,
          "face_detected_pct": round(100 * (c["frames"] - c["no_face"]) / c["frames"], 1),
          "accuracy_when_detected_pct": round(100 * c["correct"] / det, 1) if det else None})

def ppe_test(label, expected, n=60):
    from ppe_module import PPEDetector
    ppe, cam = PPEDetector(), Camera(); time.sleep(2)
    ok_n = hit = 0
    detail = {"helmet": 0, "vest": 0}
    for f in grab(cam, n, 0.2):
        ok, missing, present = ppe.check(f)
        show(f, f"PPE TEST {label}: {ok_n + 1}/{n}  seen={sorted(present)}")
        for k in present: detail[k] += 1
        pred = "ok" if ok else ("none" if missing == {"helmet", "vest"} else ("no_helmet" if "helmet" in missing else "no_vest"))
        hit += pred == expected; ok_n += 1
    cam.close()
    save({"test": "ppe", "label": label, "expected": expected, "frames": ok_n,
          "correct_pct": round(100 * hit / ok_n, 1), "helmet_seen_frames": detail["helmet"], "vest_seen_frames": detail["vest"]})

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "perf": perf(int(a[1]) if len(a) > 1 else 60)
    elif a[0] == "recog": recog(a[1], a[2], int(a[3]) if len(a) > 3 else 100)
    elif a[0] == "ppe": ppe_test(a[1], a[2], int(a[3]) if len(a) > 3 else 60)
