#!/usr/bin/env bash
# ENTRY POINT for the operator. Needs: Python 3.12 env with requirements.txt installed (or run setup.sh), internet to the HF Hub,
#   export HF_TOKEN=<the run-scoped token you were given>
#   bash run.sh
# Results (and checkpoints) are pushed to the private HF repo every 15 min and at the end. Safe to re-run: finished steps are skipped
# (keep the same RUN_ID and work dir: RUN_ID=<id printed at start> bash run.sh).
set -uo pipefail
cd "$(dirname "$0")"
export HF_REPO=${HF_REPO:-haiancol/na26-runs}
export RUN_ID=${RUN_ID:-gate1-$(date -u +%Y%m%d-%H%M)-$(git rev-parse --short HEAD 2>/dev/null || echo nogit)}
export OUT=${OUT:-$PWD/out/$RUN_ID} WITH_CKPT=${WITH_CKPT:-1} SYNC_EVERY=${SYNC_EVERY:-900}
export JOB_CMD="bash $PWD/pipeline.sh"
echo "RUN_ID=$RUN_ID  OUT=$OUT  HF_REPO=$HF_REPO"
exec bash remote/run_remote.sh
