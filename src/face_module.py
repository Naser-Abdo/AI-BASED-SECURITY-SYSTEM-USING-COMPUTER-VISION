"""Face recognition: encode known faces, match faces in frames."""
import pickle
import cv2
import numpy as np
import face_recognition
from config import KNOWN_FACES, ENCODINGS_CACHE, FACE_TOLERANCE, PROCESS_SCALE, LOW_LIGHT_BOOST, DARK_MEAN_THRESHOLD

IMG_EXT = {".jpg", ".jpeg", ".png"}

def build_encodings(force=False):
    """Encode every image in known_faces/<Name>/ (cached on disk)."""
    stamp = sorted((str(p), p.stat().st_mtime) for p in KNOWN_FACES.rglob("*")
                   if p.suffix.lower() in IMG_EXT)
    if ENCODINGS_CACHE.exists() and not force:
        data = pickle.loads(ENCODINGS_CACHE.read_bytes())
        if data.get("stamp") == stamp:
            return data["names"], data["encodings"]
    names, encs = [], []
    for person in sorted(p for p in KNOWN_FACES.iterdir() if p.is_dir()):
        for img in sorted(person.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            e = face_recognition.face_encodings(face_recognition.load_image_file(str(img)))
            if e:
                names.append(person.name); encs.append(e[0])
            else:
                print(f"[warn] no face found in {img}")
    ENCODINGS_CACHE.write_bytes(pickle.dumps({"stamp": stamp, "names": names, "encodings": encs}))
    return names, encs

def brighten(bgr):
    """Lift dim frames (CLAHE on luminance + gamma) so the face detector can find faces."""
    gray_mean = float(bgr.mean())
    if not LOW_LIGHT_BOOST or gray_mean >= DARK_MEAN_THRESHOLD:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    gamma = max(0.45, min(1.0, gray_mean / DARK_MEAN_THRESHOLD))      # darker frame -> stronger lift
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(out, lut)

class FaceRecognizer:
    def __init__(self):
        self.names, self.encodings = build_encodings()
        print(f"[faces] {len(self.encodings)} encodings, {len(set(self.names))} people")

    def recognize(self, bgr):
        """Return list of (name, box(top,right,bottom,left), distance) in full-frame coordinates."""
        small = brighten(cv2.resize(bgr, (0, 0), fx=PROCESS_SCALE, fy=PROCESS_SCALE))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model="hog")
        encs = face_recognition.face_encodings(rgb, locs)
        out = []
        for loc, enc in zip(locs, encs):
            name, dist = "Unknown", 1.0
            if self.encodings:
                d = face_recognition.face_distance(self.encodings, enc)
                i = int(np.argmin(d)); dist = float(d[i])
                if dist <= FACE_TOLERANCE:
                    name = self.names[i]
            s = 1 / PROCESS_SCALE
            out.append((name, tuple(int(v * s) for v in loc), dist))
        return out
