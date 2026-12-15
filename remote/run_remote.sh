#!/bin/bash
# Template entry point for a job run by an operator on a server we do not control.
# The operator only needs:  export HF_TOKEN=<run-scoped token we give them>;  bash run_remote.sh
# Everything under $OUT is pushed to the HF repo every SYNC_EVERY seconds and once more at the end.
set -uo pipefail
HF_REPO=${HF_REPO:?set HF_REPO=owner/name}
RUN_ID=${RUN_ID:-$(date -u +%Y%m%d-%H%M)-$(git rev-parse --short HEAD 2>/dev/null || echo nogit)}
OUT=${OUT:-$PWD/out/$RUN_ID}; SYNC_EVERY=${SYNC_EVERY:-900}; WITH_CKPT=${WITH_CKPT:-0}
mkdir -p "$OUT/logs"; HERE=$(cd "$(dirname "$0")" && pwd)
{ echo "run_id=$RUN_ID"; echo "start=$(date -u +%FT%TZ)"; echo "host=$(hostname)"; echo "commit=$(git rev-parse HEAD 2>/dev/null)";
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv 2>&1; python -V 2>&1;
  python -c "import importlib.metadata as m; print(chr(10).join(sorted(d.metadata['Name']+'=='+d.version for d in m.distributions())))" 2>&1; } > "$OUT/env.txt"
echo "RUNNING $(date -u +%FT%TZ)" > "$OUT/STATUS"
CK=""; [ "$WITH_CKPT" = 1 ] && CK="--with-ckpt"
python "$HERE/hf_sync.py" --repo "$HF_REPO" --run "$RUN_ID" --dir "$OUT" $CK --every "$SYNC_EVERY" --until-file "$OUT/DONE" > "$OUT/logs/hf_sync.log" 2>&1 &
SYNC_PID=$!
# ---- the experiment: JOB_CMD is set by the project's wrapper; it must write into $OUT ----
export OUT RUN_ID
bash -c "${JOB_CMD:?set JOB_CMD}" > "$OUT/logs/job.log" 2>&1; RC=$?
echo "rc=$RC end=$(date -u +%FT%TZ)" >> "$OUT/env.txt"
[ $RC -eq 0 ] && echo "DONE $(date -u +%FT%TZ)" > "$OUT/STATUS" || echo "FAILED rc=$RC $(date -u +%FT%TZ)" > "$OUT/STATUS"
touch "$OUT/DONE"; wait $SYNC_PID
python "$HERE/hf_sync.py" --repo "$HF_REPO" --run "$RUN_ID" --dir "$OUT" $CK >> "$OUT/logs/hf_sync.log" 2>&1   # final, includes the sync log
echo "[run_remote] $RUN_ID finished rc=$RC; results at https://huggingface.co/$HF_REPO/tree/main/runs/$RUN_ID"
exit $RC
