#!/usr/bin/env bash
# ENTRY POINT for the operator (looped-LM job). Needs: Python 3.12 env with requirements.txt (bash setup.sh makes .venv),
# internet to the HF Hub, and:  export HF_TOKEN=<the run-scoped token you were given>;  bash run.sh
# Results are pushed to the private HF repo every 15 min and at the end. Safe to re-run: finished stages are skipped
# (keep the same RUN_ID and folder: RUN_ID=<id printed at start> bash run.sh).
set -uo pipefail
cd "$(dirname "$0")"
if [ -x .venv/bin/python ] && [ "${NO_VENV:-}" != 1 ]; then export VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH"; fi
export HF_REPO=${HF_REPO:-haiancol/na26-runs}
export RUN_ID=${RUN_ID:-looped1-$(date -u +%Y%m%d-%H%M)-$(git rev-parse --short HEAD 2>/dev/null || echo nogit)}
export OUT=${OUT:-$PWD/out/$RUN_ID} WITH_CKPT=0 SYNC_EVERY=${SYNC_EVERY:-900}
export JOB_CMD="bash $PWD/pipeline.sh"
echo "RUN_ID=$RUN_ID  OUT=$OUT  HF_REPO=$HF_REPO"
command -v python > /dev/null || { echo "no 'python' on PATH: run 'bash setup.sh' first (it creates .venv, which run.sh then uses)"; exit 1; }
python preflight.py || exit 1
exec bash remote/run_remote.sh
