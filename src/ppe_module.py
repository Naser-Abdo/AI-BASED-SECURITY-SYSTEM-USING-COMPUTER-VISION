"""YOLOv8 PPE detection (helmet / vest). Disabled automatically if weights are missing."""
from config import PPE_MODEL, REQUIRED_PPE

class PPEDetector:
    def __init__(self):
        self.model = None
        if PPE_MODEL.exists():
            from ultralytics import YOLO
            self.model = YOLO(str(PPE_MODEL))
            print(f"[ppe] loaded {PPE_MODEL.name}: {self.model.names}")
        else:
            print(f"[ppe] {PPE_MODEL} not found - PPE check disabled")

    @property
    def enabled(self):
        return self.model is not None

    def check(self, bgr):
        """Return (compliant, missing_set, detected_set)."""
        r = self.model.predict(bgr, imgsz=480, conf=0.4, verbose=False)[0]
        found = {self.model.names[int(c)].lower().replace(" ", "_") for c in r.boxes.cls}
        # explicit positives / negatives (dataset has helmet, vest, no_helmet, no_vest ...)
        present = {n for n in REQUIRED_PPE if n in found}
        violated = {n for n in REQUIRED_PPE if f"no_{n}" in found}
        # a required item must be positively seen and not flagged as missing
        missing = (REQUIRED_PPE - present) | violated
        return (not missing), missing, present
