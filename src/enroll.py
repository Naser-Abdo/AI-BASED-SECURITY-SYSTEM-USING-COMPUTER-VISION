"""Enrol a person from the camera:  python enroll.py "Naser" [count] [--add]
Slowly move your head through different angles while it captures. Only sharp frames with a
detected face are kept. --add keeps existing photos and adds more."""
import sys, time, shutil, cv2, face_recognition
from config import KNOWN_FACES
from camera import Camera

args = [a for a in sys.argv[1:] if not a.startswith("--")]
name, count = args[0], int(args[1]) if len(args) > 1 else 8
add = "--add" in sys.argv
out = KNOWN_FACES / name
if not add:
    shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True, exist_ok=True)
start = len(list(out.glob("*.jpg")))
cam = Camera()
print(f"Starting in 6 s for {name}. Slowly turn your head: straight, left, right, up, down, tilt.", flush=True)
time.sleep(6)
saved, tries = 0, 0
while saved < count and tries < 400:
    tries += 1
    f = cam.read()
    h, w = f.shape[:2]
    small = cv2.resize(f, (0, 0), fx=0.5, fy=0.5)
    locs = face_recognition.face_locations(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), model="hog")
    if len(locs) != 1:
        time.sleep(0.1); continue
    t, r, b, l = [v * 2 for v in locs[0]]
    crop = f[max(t, 0):b, max(l, 0):r]
    sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    if sharp > 40:
        cv2.imwrite(str(out / f"{start + saved}.jpg"), f)
        saved += 1
        print(f"saved {saved}/{count} (face sharpness {sharp:.0f})", flush=True)
        time.sleep(1.6)
    else:
        time.sleep(0.1)
cam.close()
print("done:", saved, "photos; total", start + saved)
