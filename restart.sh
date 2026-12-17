#!/bin/sh
# Restart the live security system (stream mode).
pkill -f "src/main.py|python main.py" 2>/dev/null
sleep 2
cd "$(dirname "$0")/src" || exit 1
setsid nohup ../venv/bin/python main.py --stream > ../logs/system.log 2>&1 < /dev/null &
