#!/bin/bash
# Template entry point for a job run by an operator on a server we do not control.
# The operator only needs:  export HF_TOKEN=<run-scoped token we give them>;  bash run_remote.sh
# Everything under $OUT is pushed to the HF repo every SYNC_EVERY seconds and once more at the end.
#   - a wrong token or repo is found before the job starts, not hours later
#   - the job runs in its own process group: Ctrl-C, kill or a closed terminal stop every process it started
#   - one runner per RUN_ID; running the same RUN_ID again resumes it, and logs are appended, not replaced
#   - the last line says whether the results really are on the hub (exit 4 = job fine, upload not)
# NO_UPLOAD=1 runs without the hub (local tests).
set -uo pipefail
HF_REPO=${HF_REPO:?set HF_REPO=owner/name}
RUN_ID=${RUN_ID:-$(date -u +%Y%m%d-%H%M)-$(git rev-parse --short HEAD 2>/dev/null || echo nogit)}
OUT=${OUT:-$PWD/out/$RUN_ID}; SYNC_EVERY=${SYNC_EVERY:-900}; WITH_CKPT=${WITH_CKPT:-0}; NO_UPLOAD=${NO_UPLOAD:-0}
: "${JOB_CMD:?set JOB_CMD}"
mkdir -p "$OUT/logs"; HERE=$(cd "$(dirname "$0")" && pwd)
URL="https://huggingface.co/$HF_REPO/tree/main/runs/$RUN_ID"
say() { echo "[run_remote] $*"; }
now() { date -u +%FT%TZ; }
PYBIN=$(command -v python) || { say "no 'python' on PATH"; exit 1; }  # absolute: the commands printed below work in any shell
# With `bash run.sh | tee log`, Ctrl-C kills tee too. Writing a message to the dead pipe must not kill this script
# before it has stopped the job. (A handler, not "ignore": the job's own processes keep the default.)
trap : PIPE

# One runner per RUN_ID. The job's processes inherit the lock, so it stays held while any of them is alive.
if command -v flock > /dev/null 2>&1; then
  exec 9> "$OUT/.run.lock"
  if ! flock -n 9; then
    say "$RUN_ID is already running here, or processes of an earlier attempt are still alive."
    say "see them: pgrep -af \"$OUT\"     stop them: kill -- -\$(cat \"$OUT/.job.pgid\")"
    exit 1
  fi
else
  say "warning: no 'flock' on this machine, so nothing stops a second run.sh for the same RUN_ID. Start only one."
fi

rm -f "$OUT/DONE"   # left by an earlier attempt: it would end the periodic sync of this one at once
{ echo "==== attempt $(now) ===="; echo "run_id=$RUN_ID"; echo "start=$(now)"; echo "host=$(hostname)"; echo "commit=$(git rev-parse HEAD 2>/dev/null)";
  git rev-parse --git-dir > /dev/null 2>&1 && echo "uncommitted_files=$(git status --porcelain | wc -l | tr -d ' ') diff_sha256=$(git diff HEAD | sha256sum | cut -c1-16)";
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv 2>&1; python -V 2>&1;
  python -c "import importlib.metadata as m; print(chr(10).join(sorted(d.metadata['Name']+'=='+d.version for d in m.distributions())))" 2>&1; } >> "$OUT/env.txt"
echo "RUNNING $(now)" > "$OUT/STATUS"
SYNC=("$PYBIN" "$HERE/hf_sync.py" --repo "$HF_REPO" --run "$RUN_ID" --dir "$OUT"); [ "$WITH_CKPT" = 1 ] && SYNC+=(--with-ckpt)
SYNC_PID=""
if [ "$NO_UPLOAD" != 1 ]; then
  if ! "${SYNC[@]}" >> "$OUT/logs/hf_sync.log" 2>&1 9>&-; then
    say "cannot upload to https://huggingface.co/$HF_REPO: wrong or missing HF_TOKEN, no write access to that repo, or no network."
    tail -n 3 "$OUT/logs/hf_sync.log" | sed 's/^/    /'
    say "Nothing was started. Fix it and run again (NO_UPLOAD=1 runs without uploading)."
    echo "FAILED upload-check $(now)" > "$OUT/STATUS"
    exit 2
  fi
  "${SYNC[@]}" --every "$SYNC_EVERY" --until-file "$OUT/DONE" >> "$OUT/logs/hf_sync.log" 2>&1 9>&- &
  SYNC_PID=$!
fi

# ---- the experiment: JOB_CMD is set by the project's wrapper; it must write into $OUT ----
export OUT RUN_ID
echo "==== attempt $(now) ====" >> "$OUT/logs/job.log"
SEEN=$(wc -l < "$OUT/logs/job.log")  # lines of earlier attempts: the terminal shows what comes after them
STOP=""; JOB_PID=""
stop_job() {  # first the kill, then the message: the terminal may be gone
  [ -n "$STOP" ] && return 0
  STOP=$1
  [ -n "$JOB_PID" ] && kill -TERM -- "-$JOB_PID" 2> /dev/null
  say "caught $1: stopping the job and everything it started ..."
}
trap 'stop_job INT' INT; trap 'stop_job TERM' TERM; trap 'stop_job HUP' HUP
set -m   # job control on for one command: the job becomes the leader of its own process group
bash -c "$JOB_CMD" >> "$OUT/logs/job.log" 2>&1 < /dev/null &
JOB_PID=$!
set +m
echo "$JOB_PID" > "$OUT/.job.pgid"
[ -n "$STOP" ] && kill -TERM -- "-$JOB_PID" 2> /dev/null  # the signal came while the job was being started
say "$RUN_ID running. Full log: $OUT/logs/job.log   Ctrl-C stops everything; RUN_ID=$RUN_ID resumes."
# The job's progress lines, in the terminal. GNU tail leaves by itself once the job has ended and its last line is printed.
FOLLOW=(); tail --pid=$$ -n 0 /dev/null > /dev/null 2>&1 && FOLLOW=(--pid="$JOB_PID" -s 0.5)
tail ${FOLLOW[@]+"${FOLLOW[@]}"} -n "+$((SEEN + 1))" -F "$OUT/logs/job.log" 2> /dev/null 9>&- &
TAIL_PID=$!
RC=0
while :; do  # a trapped signal interrupts wait: go on waiting until the job itself has ended
  wait "$JOB_PID"; RC=$?
  kill -0 "$JOB_PID" 2> /dev/null || break
done
STOPPED=$STOP
# Nothing the job started may outlive it: workers after a stop, a background download after a failed step.
kill -TERM -- "-$JOB_PID" 2> /dev/null
for _ in $(seq 1 "${KILL_AFTER:-15}"); do kill -0 -- "-$JOB_PID" 2> /dev/null || break; sleep 1; done
kill -KILL -- "-$JOB_PID" 2> /dev/null
for _ in $(seq 1 20); do kill -0 "$TAIL_PID" 2> /dev/null || break; sleep 0.5; done  # the last lines are being printed
kill "$TAIL_PID" 2> /dev/null; wait "$TAIL_PID" 2> /dev/null

echo "rc=$RC end=$(now)${STOPPED:+ stopped_by=$STOPPED}" >> "$OUT/env.txt"
if [ -n "$STOPPED" ]; then
  echo "STOPPED by $STOPPED $(now)" > "$OUT/STATUS"; [ "$RC" -eq 0 ] && RC=130
elif [ "$RC" -eq 0 ]; then echo "DONE $(now)" > "$OUT/STATUS"
else echo "FAILED rc=$RC $(now)" > "$OUT/STATUS"; fi

if [ "$NO_UPLOAD" = 1 ]; then
  say "$RUN_ID finished rc=$RC; NO_UPLOAD=1, so the results are only in $OUT"
else
  touch "$OUT/DONE"; wait "$SYNC_PID" 2> /dev/null   # the periodic sync sees DONE within a second, syncs once more and leaves
  if "${SYNC[@]}" --verify >> "$OUT/logs/hf_sync.log" 2>&1 9>&-; then
    say "$RUN_ID finished rc=$RC; $(grep -o 'verified [0-9]* files' "$OUT/logs/hf_sync.log" | tail -n 1 | cut -d' ' -f2) files are on $URL"
  else
    say "$RUN_ID finished rc=$RC, but the UPLOAD FAILED: the results are ONLY on this machine, in $OUT"
    tail -n 3 "$OUT/logs/hf_sync.log" | sed 's/^/    /'
    say "Keep this machine. Retry the upload with: ${SYNC[*]} --verify   (HF_TOKEN must be set in that shell)"
    [ "$RC" -eq 0 ] && RC=4
  fi
fi
[ "$RC" -ne 0 ] && [ "$RC" -ne 4 ] && say "The run is not complete. After fixing the cause shown above, resume with: RUN_ID=$RUN_ID bash run.sh"
exit "$RC"
