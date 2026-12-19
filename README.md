# NA_ARR_JAN: how to run

> **New job (Dec 2026): the looped-LM job lives in [`looped/`](looped/README.md). Run it from that folder; it has its own setup.sh, run.sh and README.** The instructions below are for the earlier gate-1 job.

Research job: data prep → teacher sampling → 6 small fine-tunes → generation → LLM-judge scoring.
Everything (results, logs, checkpoints) uploads automatically to a private Hugging Face repo. You don't need to send anything back.

## Requirements
- Linux, 1-4 NVIDIA GPUs with ≥80 GB each (built for 2-4×H200). NVIDIA driver ≥ 580 (CUDA 13) for the pinned torch; see Troubleshooting if older.
- Python 3.12, internet access to huggingface.co, ~150 GB free disk where you clone this repo.
- The `HF_TOKEN` you were given. It can write only to the results repo.

## Run (3 commands)
```bash
git clone https://github.com/haian1910/NA_ARR_JAN && cd NA_ARR_JAN
bash setup.sh && source .venv/bin/activate   # one-time: creates .venv with pinned packages (~10 min)
export HF_TOKEN=hf_xxx && bash run.sh       # whole job, ~3-5 h on 2×H200
```
Running inside `tmux`/`screen` is recommended. By default it uses all visible GPUs. To restrict it: `CUDA_VISIBLE_DEVICES=0,1 bash run.sh`.

The first lines print `RUN_ID=gate1-...`. The last line prints the results URL and the exit code (0 = success).

## If it stops (crash, preemption, Ctrl-C)
Re-run with the same id, from the same folder:
```bash
RUN_ID=gate1-YYYYMMDD-HHMM-xxxxxxx bash run.sh
```
Finished steps are skipped automatically. Partial results are already on HF, since the sync runs every 15 minutes.

## What uses the GPUs
| Stage | Model | Per GPU | Approx. time (2×H200) |
|---|---|---|---|
| teacher sampling (vLLM) | 3 × 7-8B instruct | one model at a time | ~30-45 min |
| fine-tune ×6 | Qwen3-1.7B-Base, full FT, bf16 autocast | one run at a time (~80 GB) | ~15 min |
| generation ×7 (vLLM) | fine-tuned students | one at a time | ~15 min |
| judge (vLLM) | Mistral-Small-3.1-24B, bf16 | one copy per GPU | ~1-2 h |

The code uses FlashAttention (vLLM, and torch SDPA in training), fused AdamW, no gradient checkpointing, and parallel lanes across GPUs. Independent runs go on separate GPUs instead of DDP: the models are small, so this keeps GPUs busy without communication cost.

## Troubleshooting
- **`HF_TOKEN is not set`**: run `export HF_TOKEN=...` in the same shell.
- **Older NVIDIA driver / CUDA 12**: before `pip install -r requirements.txt`, install a matching torch, e.g. `pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu128`. Then delete the `torch==` line from requirements.txt.
- **Out of memory in a fine-tune** (GPUs < 80 GB): start a NEW run (no RUN_ID) with `G1_SFT_ARGS="--micro 8 --gc" bash run.sh`. A resumed run refuses changed settings on purpose.
- **Anything else**: the failing step's log is in `out/<RUN_ID>/logs/` and is uploaded too. Send the owner the RUN_ID.

## Files
`run.sh` (entry point) → `remote/run_remote.sh` (env capture, status, HF sync) → `pipeline.sh` (stages). Python: `prep.py`, `gen.py`, `select_train.py`, `sft.py`, `judge.py`, `analyze.py`, `summary.py`, `download.py`, `common.py`.
