#!/bin/sh
cd "$(dirname "$0")/src" || exit 1
../venv/bin/python diag_fight.py 20 2>&1 | grep -v -E "INFO|WARN" | tail -3
