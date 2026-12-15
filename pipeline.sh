#!/usr/bin/env bash
# Gate 1 pipeline (runs inside remote/run_remote.sh; $OUT is synced to HF). Resumable: every step skips finished outputs.
# download -> prep -> 3 teachers sample the SFT pool -> matched-dose selection (reserve if short) -> 6 SFT runs + eval gen
# (+ base reference) -> judge pass 1 (usability) -> judge pass 2 (idea groups, + 10% reversed-order check).
set -uo pipefail
cd "$(dirname "$0")"
export G1_OUT=$OUT G1_BASE=${G1_BASE:-$PWD/work}
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
PY=${PY:-python}
SMOKE=${G1_SMOKE:-}
BK=vllm; LIM=""; SFTX=""; NEW=1024; TNEW=512
if [ -n "$SMOKE" ]; then BK=${G1_SMOKE_BACKEND:-hf}; LIM="--limit ${G1_SMOKE_LIMIT:-4}"; SFTX="--smoke"; NEW=24; TNEW=64; fi
mkdir -p "$OUT"/{logs,teacher,eval,judge,manifest,ckpt}
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -E "^[0-9]+$"); fi
[ ${#GPUS[@]} -eq 0 ] && GPUS=(cpu)
NG=${#GPUS[@]}
mp() { $PY -c "from common import model_path; print(model_path('$1'))"; }
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

step() {  # $1 gpu, $2 name, rest = command
  local g=$1 name=$2; shift 2
  if [ "$g" = cpu ]; then CUDA_VISIBLE_DEVICES= "$@" > "$OUT/logs/$name.log" 2>&1; else CUDA_VISIBLE_DEVICES=$g "$@" > "$OUT/logs/$name.log" 2>&1; fi
  local rc=$?
  log "$name gpu=$g rc=$rc :: $(grep -E '^(gen|sft|select|prep|judge|download)' "$OUT/logs/$name.log" | tail -1)"
  [ $rc -ne 0 ] && tail -20 "$OUT/logs/$name.log"
  return $rc
}

lanes() {  # run "task" lines (one shell command each) round-robin over GPUs, NG lanes in parallel; fail if any fails
  local -a tasks=("$@") pids=(); local i g
  for ((i = 0; i < NG; i++)); do
    ( for ((k = i; k < ${#tasks[@]}; k += NG)); do eval "${tasks[$k]//@GPU@/${GPUS[$i]}}" || exit 1; done ) & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; return $rc
}

log "gate1 start gpus=${GPUS[*]} smoke=${SMOKE:-no} backend=$BK"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv 2>/dev/null
$PY -c "import sys, torch, transformers; print('env', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
$PY -c "import vllm; print('vllm', vllm.__version__)" 2>/dev/null || echo "vllm missing"

# Frozen manifest: outputs of this RUN_ID are reused only if parameters and generation/training code are unchanged.
CORE=$(cat common.py download.py prep.py gen.py select_train.py sft.py pipeline.sh | sha256sum | cut -c1-16)  # pipeline.sh holds the generation flags
CFG="new=$NEW tnew=$TNEW lim=$LIM smoke=${SMOKE:-} backend=$BK sft_args=${G1_SFT_ARGS:-} core_code=$CORE"; CF=$OUT/manifest/config.txt
if [ -f "$CF" ]; then [ "$(cat "$CF")" = "$CFG" ] || { log "parameters or generation/training code differ from the first run of this RUN_ID ($(cat "$CF") vs $CFG); refusing to reuse outputs: start a new RUN_ID"; exit 1; }
else echo "$CFG" > "$CF"; fi
# Judge code may be fixed between resumes: if it changed, earlier judge outputs are moved aside and judging reruns.
JD=$(sha256sum judge.py | cut -c1-16); JF=$OUT/manifest/judge_code.txt
if [ -f "$JF" ] && [ "$(cat "$JF")" != "$JD" ]; then  # fail closed: never record the new digest over old judge outputs
  if [ -d "$OUT/judge" ]; then
    mv "$OUT/judge" "$OUT/judge_superseded_$(date -u +%Y%m%dT%H%M%S)" || { log "cannot archive old judge outputs; abort"; exit 1; }
  fi
  rm -f "$OUT/summary.json" || { log "cannot remove old summary; abort"; exit 1; }
  mkdir -p "$OUT/judge" || { log "cannot create judge dir; abort"; exit 1; }
  log "judge.py changed: previous judge outputs superseded, judging reruns"
fi
echo "$JD" > "$JF.tmp" && mv "$JF.tmp" "$JF" || { log "cannot record judge digest; abort"; exit 1; }
echo "$(date -u +%FT%TZ) commit=$(git rev-parse HEAD 2>/dev/null || echo none)" >> "$OUT/manifest/commits.txt"
step "${GPUS[0]}" download $PY download.py ${SMOKE:+--data-only} || exit 1
step "${GPUS[0]}" prep $PY prep.py || exit 1

teach() {  # $1 pool (sft|reserve)
  local t; local -a T=()
  for t in qwen3_8b olmo3_7b granite33_8b; do
    T+=("step @GPU@ gen_$1_$t $PY gen.py --model $(mp $t) --prompts $OUT/prompts/$1.jsonl --out $OUT/teacher/$t.$1.jsonl --mode chat --n 8 --temp 1.0 --top_p 0.95 --max_new $TNEW --max_len 2048 --seed 0 --backend $BK $LIM")
  done
  lanes "${T[@]}"
}
teach sft || exit 1
step "${GPUS[0]}" select $PY select_train.py ${G1_SMOKE:+--n ${G1_SMOKE_NTRAIN:-3}}; rc=$?
if [ $rc -eq 3 ]; then
  log "main pool short: sampling the preregistered reserve"
  teach reserve || exit 1
  step "${GPUS[0]}" select_reserve $PY select_train.py ${G1_SMOKE:+--n ${G1_SMOKE_NTRAIN:-3}}; rc=$?
fi
[ $rc -eq 0 ] || { log "selection failed rc=$rc: stop before SFT"; exit 1; }

ST=$(mp qwen3_1p7b)
R=("step @GPU@ gen_eval_B_qwen3_1p7b $PY gen.py --model $ST --prompts $OUT/prompts/eval.jsonl --out $OUT/eval/B_qwen3_1p7b.jsonl --mode plain --n 8 --temp 1.0 --top_p 1.0 --max_new $NEW --seed 0 --backend $BK $LIM")
for sd in 0 1 2; do for arm in granite33_8b human; do
  n="S_qwen3_1p7b__${arm}__s${sd}"
  R+=("step @GPU@ sft_$n $PY sft.py --student $ST --ids $OUT/prompts/train_ids.json --source $arm --records $OUT/manifest/train_records_$arm.jsonl --out $OUT/ckpt/$n --seed $sd $SFTX ${G1_SFT_ARGS:-} && step @GPU@ gen_eval_$n $PY gen.py --model $OUT/ckpt/$n --prompts $OUT/prompts/eval.jsonl --out $OUT/eval/$n.jsonl --mode plain --n 8 --temp 1.0 --top_p 1.0 --max_new $NEW --seed $sd --backend $BK $LIM")
done; done
lanes "${R[@]}" || { log "some SFT/eval runs failed"; exit 1; }
sha256sum "$OUT"/manifest/train_records_*.jsonl "$OUT"/prompts/*.json* > "$OUT/manifest/sha256.txt"

J=$(mp judge)
# judge: one process per GPU (24B model loaded once per GPU), work split across GPUs
RUNS=("$OUT"/eval/S_*.jsonl); P1=(); P2=()
for ((i = 0; i < NG && i < ${#RUNS[@]}; i++)); do
  mine=(); for ((k = i; k < ${#RUNS[@]}; k += NG)); do mine+=("${RUNS[$k]}"); done
  P1+=("step @GPU@ judge_p1_lane$i $PY judge.py --model $J --stage p1 --runs ${mine[*]} --backend $BK")
done
lanes "${P1[@]}" || { log "judge pass 1 failed"; exit 1; }
SD=(0 1 2)
for ((i = 0; i < NG && i < 3; i++)); do
  mine=(); for ((k = i; k < 3; k += NG)); do mine+=("${SD[$k]}"); done
  P2+=("step @GPU@ judge_p2_lane$i $PY judge.py --model $J --stage p2 --seeds ${mine[*]} --backend $BK")
done
lanes "${P2[@]}" || { log "judge pass 2 failed"; exit 1; }
step "${GPUS[0]}" summary $PY summary.py || { log "summary failed"; exit 1; }
log "gate1 done"
