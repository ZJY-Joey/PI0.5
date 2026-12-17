#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
python3 -B prepare_8000.py
sha256sum plan.json starts/splits.csv starts/*.npz worker.py prepare_8000.py checkpoint.json run.sh audit.py verify_all.sh >frozen.sha256
bash "$PWD/run.sh" >controller.log 2>&1
bash "$PWD/verify_all.sh" >audit.log 2>&1
echo "DONE $(date -Is)"
