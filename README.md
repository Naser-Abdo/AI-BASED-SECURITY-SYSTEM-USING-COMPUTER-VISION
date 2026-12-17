# AI-Based Security System Using Computer Vision

A Raspberry Pi camera system that runs on the device itself. It recognises known people for attendance and alerts on unknown faces. It also checks that people wear safety gear (helmet and vest) and detects falls. Alerts go to Telegram, and a small web dashboard shows the live feed and logs.

## Features

- **Face recognition and attendance**: known people are enrolled from the camera. Each recognised person is checked in at most once per hour (CSV log).
- **Unknown-person alerts**: a face has to stay unknown for a few seconds before an alert is sent. A tracker smooths identities over time, so one bad frame doesn't trigger an alert.
- **PPE check**: a YOLOv8 model detects helmets and vests and alerts when a known person is missing one.
- **Fall detection**: YOLOv8-pose keypoints; a person who was upright and is now lying down for 2 s raises an alert.
- **Covered-face alert**: a person facing the camera with no detectable face (e.g. a mask) is flagged.
- **Telegram alerts** with a snapshot. If no bot token is configured, alerts are logged locally.
- **Live view** (MJPEG on port 8001) and a **dashboard** (port 8000) with attendance, events and recent alert photos. Both use only the Python standard library.
- **Low-light handling**: longer exposure and brightening for dim frames.

A "possible fight" heuristic (two people close together with fast arm movement) is in the code but turned off by default.

## How it works

```
camera ─► face recognition ─► tracker ─► unknown? ─► alert
                                     └─► known ─► attendance log ─► PPE check ─► safety alert
camera ─► YOLOv8-pose ─► fall / covered-face detection ─► alert
```

| File | Role |
|---|---|
| `src/main.py` | main loop |
| `src/camera.py` | Picamera2 on the Pi, OpenCV elsewhere |
| `src/face_module.py` | face encodings (cached) and matching |
| `src/tracker.py` | identity smoothing over time |
| `src/ppe_module.py` | YOLOv8 helmet / vest detection |
| `src/activity_module.py` | fall and possible-fight detection from pose keypoints |
| `src/attendance.py` | attendance and event CSV logs |
| `src/notifier.py` | Telegram alerts and snapshots |
| `src/stream.py`, `src/dashboard.py` | live view and web dashboard |
| `src/enroll.py` | enrol a person from the camera |
| `src/evaluate.py` | speed, recognition and PPE evaluation harness |
| `src/config.py` | all settings and thresholds |

## PPE model training

The PPE model is YOLOv8n fine-tuned on the Ultralytics Construction-PPE dataset (CC BY 4.0): 50 epochs at 640 px. Final validation results:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.879 | 0.688 | 0.763 | 0.543 |

![Training results](docs/training/results.png)

Run settings and per-epoch metrics are in `docs/training/`.

## Setup (Raspberry Pi)

```sh
sudo apt install python3-picamera2
python3 -m venv --system-site-packages venv
venv/bin/pip install -r requirements.txt
cp .env.example .env        # add TELEGRAM_TOKEN, then run src/telegram_setup.py
```

Put the model weights in `models/` (`ppe.pt` from training, `yolov8n-pose.pt` from Ultralytics). They aren't stored in this repo.

```sh
cd src
../venv/bin/python enroll.py "Name"     # enrol a person
cd .. && ./run.sh                        # live system (:8001) + dashboard (:8000)
./stopall.sh                             # stop everything
```

## Privacy

Face photos, alert snapshots, attendance logs, the face-encoding cache, the dataset and model weights are all git-ignored and never committed.

## Tech

Python, OpenCV, dlib / face_recognition, Ultralytics YOLOv8 (detection and pose), Picamera2, Telegram Bot API, Raspberry Pi.
