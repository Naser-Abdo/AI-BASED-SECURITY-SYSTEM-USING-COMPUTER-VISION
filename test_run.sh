#!/bin/sh
cd "$(dirname "$0")/src" || exit 1
../venv/bin/python main.py --max-seconds 25 2>&1 | grep -v -E "INFO|WARN" | tail -8
tail -3 ../logs/events.csv
