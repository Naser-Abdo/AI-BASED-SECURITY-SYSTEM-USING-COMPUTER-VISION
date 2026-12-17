#!/bin/sh
# Starts the security system (live stream on :8001) and the dashboard (:8000). Used at boot via cron @reboot.
cd "$(dirname "$0")/src" || exit 1
sleep 20   # let network/camera come up at boot
../venv/bin/python dashboard.py >> ../logs/dashboard.log 2>&1 &
exec ../venv/bin/python main.py --stream >> ../logs/system.log 2>&1
