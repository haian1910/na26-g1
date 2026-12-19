#!/usr/bin/env bash
# Looped-LM job (runs inside remote/run_remote.sh; $OUT is synced to HF). Resumable: outputs are reused only when their
# sidecars prove the same inputs, args, code and flags. download (pinned) -> prep (pinned digests) -> queue_run.py.
set -uo pipefail
cd "$(dirname "$0")"
export LP_OUT=$OUT LP_BASE=${LP_BASE:-$PWD/work}
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}   # see NA_ARR_JAN pipeline.sh (operator fix)
PY=${PY:-python}
mkdir -p "$OUT"/{logs,manifest,prompts}
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
log "looped job start"
# the job clock starts at the FIRST start of this RUN_ID and is reused on resume (queue_run.py reads it)
# a changed LP_STOP_H on resume is refused by queue_run.py (the persisted stop_h wins unless LP_DEADLINE_RESET=1)
{ [ -f "$OUT/manifest/deadline.json" ] && [ "${LP_DEADLINE_RESET:-}" != 1 ]; } || $PY -c "import json,time; t=time.time(); json.dump({'t0': t, 't0_utc': time.strftime('%FT%TZ', time.gmtime(t)), 'stop_h': float('${LP_STOP_H:-19}')}, open('$OUT/manifest/deadline.json','w'))" \
  || { log "cannot write the deadline file"; exit 1; }
unset LP_DEADLINE_RESET  # a reset (exactly "1", owner decision) happens here only: the queue keeps this clock
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv 2>/dev/null
$PY -c "import sys, torch; print('env', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)" || exit 1
# reuse guard: one code digest + output-changing flags per RUN_ID
GUARD=$($PY -c "import json; from common import code_digest, run_flags; print(code_digest() + ' ' + json.dumps(run_flags(), sort_keys=True))") \
  || { log "cannot compute the code digest"; exit 1; }
[ -n "$GUARD" ] || { log "empty code digest"; exit 1; }
CF=$OUT/manifest/core_code.txt
if [ -f "$CF" ]; then [ "$(cat "$CF")" = "$GUARD" ] || { log "code or flags changed since the first attempt of this RUN_ID: start a new RUN_ID"; exit 1; }
else echo "$GUARD" > "$CF"; fi
TS=$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT/manifest/attempts"
sha256sum *.py pipeline.sh tours/* > "$OUT/manifest/attempts/${TS}_code_sha256.txt" || { log "cannot hash the code"; exit 1; }
cp "$OUT/manifest/attempts/${TS}_code_sha256.txt" "$OUT/manifest/code_sha256.txt"
# seconds left before the stop time of this RUN_ID (download and prep are bounded by it)
rem() { $PY -c "import json,time; d=json.load(open('$OUT/manifest/deadline.json')); print(max(0, int(d['t0'] + float(d['stop_h']) * 3600 - time.time())))"; }
echo "$(date -u +%FT%TZ) commit=$(git rev-parse HEAD 2>/dev/null || echo none)" >> "$OUT/manifest/commits.txt"
ok=0
for a in 1 2 3; do
  R=$(rem); [ "$R" -gt 0 ] || { log "stop time reached before the download finished"; break; }
  if timeout -k 60 "$R" $PY download.py >> "$OUT/logs/download.log" 2>&1; then ok=1; break; fi
  log "download attempt $a failed"; [ "$(rem)" -gt 60 ] && sleep 60
done
[ $ok = 1 ] || { log "download failed: see logs/download.log"; exit 1; }
log "download done"
R=$(rem); [ "$R" -gt 0 ] || { log "stop time reached before prep"; exit 1; }
timeout -k 60 "$R" $PY prep.py >> "$OUT/logs/prep.log" 2>&1 || { log "prep failed"; tail -20 "$OUT/logs/prep.log"; exit 1; }
log "prep done"
$PY queue_run.py; rc=$?
log "looped job end rc=$rc"
exit $rc
