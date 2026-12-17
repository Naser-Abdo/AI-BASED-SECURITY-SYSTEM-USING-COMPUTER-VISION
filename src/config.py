"""Central configuration. Secrets come from environment / .env, never hard-coded."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
KNOWN_FACES = BASE / "known_faces"      # known_faces/<Name>/*.jpg
CAPTURES = BASE / "captures"
LOGS = BASE / "logs"
MODELS = BASE / "models"
ATTENDANCE_CSV = LOGS / "attendance.csv"
EVENTS_CSV = LOGS / "events.csv"
ENCODINGS_CACHE = MODELS / "encodings.pkl"
PPE_MODEL = MODELS / "ppe.pt"           # YOLOv8 weights (helmet / vest)

FRAME_SIZE = (1280, 720)
LOW_LIGHT_BOOST = True       # longer exposure + brighten dim frames before face detection
DARK_MEAN_THRESHOLD = 90     # frame mean brightness (0-255) below this counts as dim
CAMERA_ROTATE_180 = True     # camera mounted upside down; set False when mounted upright
PROCESS_SCALE = 0.5          # downscale before face detection (speed)
PROCESS_EVERY_N = 3          # run recognition every Nth frame
FACE_TOLERANCE = 0.5         # distance <= this -> known
UNCERTAIN_MAX = 0.6          # between FACE_TOLERANCE and this -> uncertain (no alert)
UNKNOWN_CONFIRM_S = 4        # face must stay unknown this long before an alert
STICKY_S = 8                 # keep a recognised identity this long if the face briefly fails
ATTENDANCE_COOLDOWN_S = 3600 # one check-in per person per hour
UNKNOWN_COOLDOWN_S = 30      # min seconds between unknown-person alerts
PPE_REARM_S = 120            # a person's PPE alert re-arms after they've been out of view this long
REQUIRED_PPE = {"helmet", "vest"}

def _load_env():
    f = BASE / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
_load_env()
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

# ---- Activity monitoring (fall / possible fight) -------------------------------------------
ACTIVITY_ENABLED = True
POSE_MODEL = MODELS / "yolov8n-pose.pt"   # official Ultralytics pose weights
POSE_IMGSZ = 416
FALL_CONFIRM_S = 2.0         # must stay lying this long (after being upright) to count as a fall
FALL_ANGLE_DEG = 55          # torso more than this far from vertical = lying
FIGHT_SPEED = 2.2            # arm speed in body-heights per second (both people) ...
FIGHT_CONFIRM_S = 1.5        # ... sustained this long while close together = possible fight
ACTIVITY_COOLDOWN_S = 60     # min seconds between alerts of the same kind

FIGHT_ENABLED = False        # possible-fight heuristic switched off (kept in code, not used)
MASK_ENABLED = True          # alert when a person faces the camera but no face can be found on them
MASK_CONFIRM_S = 3.0
