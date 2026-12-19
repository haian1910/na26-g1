# looped/: how to run (looped-LM job, 2x H200)

This job is inference only, with no training. It runs two small looped language models (ByteDance Ouro-2.6B and Ouro-1.4B), one per GPU, through a queue of generation and scoring stages. A 24B judge model (Mistral-Small-3.1) then scores some of the outputs.
Results upload automatically to a private Hugging Face repo, so you don't need to send anything back.

## Requirements
- Linux with 2 NVIDIA GPUs of 80 GB or more each (built for 2x H200). One GPU also works, but takes about twice as long.
- NVIDIA driver 580 or newer (CUDA 13) for the pinned torch.
- Python 3.12, internet access to huggingface.co, github.com, raw.githubusercontent.com and nlp.cs.princeton.edu.
- About 100 GB of free disk.
- The `HF_TOKEN` you were given. It can write only to the results repo.

## Run (3 commands)
```bash
git clone https://github.com/haian1910/NA_ARR_JAN && cd NA_ARR_JAN/looped
bash setup.sh && source .venv/bin/activate     # one-time: creates .venv with the pinned packages (same set as gate 1)
export HF_TOKEN=hf_xxx && bash run.sh          # whole job; a wall-clock cap of 19 h is built in
```
Running inside `tmux` or `screen` is recommended. The first lines print `RUN_ID=looped1-...`. The last line prints the results URL and the exit code (0 = success).

## If it stops (crash, preemption, Ctrl-C)
Run it again with the same id, from the same folder:
```bash
RUN_ID=looped1-YYYYMMDD-HHMM-xxxxxxx bash run.sh
```
Finished outputs are reused only if their checksums still match. Partial results are already on HF, because the sync runs every 15 minutes.
The 19 h clock starts at the **first** start of a RUN_ID and keeps running across restarts.

## What runs
| Stage | GPU work | Notes |
|---|---|---|
| download + prep | none | pinned model and dataset revisions; input digests are checked |
| checks | each GPU | correctness checks of the custom model code on the GPU, plus a short speed benchmark |
| experiment A | each GPU (1 model per GPU) | short factual answers, then teacher-forced scoring |
| experiment B | each GPU | paired sampling, short and long answers |
| judge | each GPU, after its model's generation | Mistral-Small-3.1-24B via vLLM, greedy |

The Ouro models run on our own small PyTorch implementation (`ouro_lite.py`), not on vLLM. vLLM 0.27.1 no longer supports Ouro, so vLLM is used only for the judge.
Optional stages that would not finish before the 19 h cap are skipped automatically, in a fixed order, and the skips are logged in `out/<RUN_ID>/manifest/skipped.json`. No stage starts after 19 h. A stage still running at 19.5 h is stopped so the final upload can happen.
The exit code is 0 only if every stage that ran succeeded and every required output is present and verified. The summary is in `out/<RUN_ID>/manifest/queue_end.json`. A nonzero exit is not your fault: send the owner the RUN_ID.

## Troubleshooting
- **`HF_TOKEN is not set`**: run `export HF_TOKEN=...` in the same shell.
- **Older NVIDIA driver / CUDA 12**: before installing, use a matching torch, e.g. `pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu128`. Then delete the `torch==` line from requirements.txt.
- **`checks` failed**: send the owner the RUN_ID. The log is `out/<RUN_ID>/logs/<model>.checks.log`. Do not change the code.
- **Anything else**: the failing stage's log is in `out/<RUN_ID>/logs/` and is uploaded too. Send the owner the RUN_ID.

## Files
- Entry and control: `run.sh` (entry point) → `remote/run_remote.sh` (environment capture, status, HF sync; from the operator's version of gate 1) → `pipeline.sh` → `queue_run.py` (lanes, priorities, time cap).
- Model and decoding: `ouro_lite.py` (Ouro forward pass, verified against the official code), `engine.py` (batched decoding and scoring), `samplers.py`.
- Stages: `exp_a.py`, `exp_b.py`, `judge_b.py`, `checks.py`, `prep.py`, `download.py`.
- `tours/` holds precomputed vocabulary orders.
- `tests/`: CPU checks (reference parity, sampler marginals).
