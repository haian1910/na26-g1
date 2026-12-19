#!/usr/bin/env bash
# One-time: create .venv with the pinned packages (skip if your env already has them; run.sh uses .venv by itself).
# Installs with uv (parallel downloads: about a minute on a fast line) and falls back to plain pip (~10 min).
# With uv the environment gets uv's own Python 3.12, whatever the machine has: it ships its C headers, which torch
# needs to compile GPU kernels at first use. A system Python often has none (Ubuntu: python3.12-dev).
set -euo pipefail
cd "$(dirname "$0")"
UV=$(command -v uv || true)
if [ -z "$UV" ] && command -v curl > /dev/null 2>&1; then  # uv's installer: one binary into .uv/, nothing else is touched
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.uv" sh > /dev/null 2>&1 && UV="$PWD/.uv/uv" || true
fi
if [ -n "$UV" ]; then
  [ -x .venv/bin/python ] || "$UV" venv --python 3.12 --python-preference only-managed --seed .venv
  "$UV" pip install --python .venv/bin/python -r requirements.txt
else
  echo "setup: uv is not available (no curl?): using the system python3.12 and pip"
  [ -x .venv/bin/python ] || python3.12 -m venv .venv
  .venv/bin/pip install -q -U pip
  .venv/bin/pip install -r requirements.txt
fi
.venv/bin/python - << 'PY'
import os, sys, sysconfig, torch, transformers
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(),
      "transformers", transformers.__version__)
if not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
    sys.exit("setup: this Python has no C headers (Python.h); torch needs them to compile its GPU kernels.\n"
             "       Install them (Ubuntu: apt-get install python3.12-dev), or install uv, delete .venv and run setup.sh again.")
PY
echo "done: run  export HF_TOKEN=<token> && bash run.sh"
