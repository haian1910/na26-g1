#!/usr/bin/env bash
# Optional: create a venv with the pinned packages (skip if your env already has them).
set -euo pipefail
cd "$(dirname "$0")"
python3.12 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
echo "done: run  . .venv/bin/activate && bash run.sh"
