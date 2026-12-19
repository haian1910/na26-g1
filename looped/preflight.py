"""Checks that take seconds and would otherwise cost an hour of GPU time: token, GPUs already in use, disk, packages, driver.
Prints every problem and exits 1. BUSY_OK=1, DISK_OK=1 and PINS_OK=1 skip one check each; a CPU smoke test (LP_SMOKE)
only needs the token. (Adapted from NA_ARR_JAN preflight.py, operator version.)"""
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))

MODELS_GB, CKPT_GB = 60, 0    # Ouro-2.6B + Ouro-1.4B + Mistral-Small-3.1-24B judge; no checkpoints


def gpus():
    """(index, used MiB, total MiB) for the GPUs this run will use."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = [[x.strip() for x in line.split(",")] for line in out.splitlines()]
    rows = [(r[0], int(r[1]), int(r[2])) for r in rows if len(r) == 3 and r[1].isdigit() and r[2].isdigit()]
    want = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    mine = [r for r in rows if r[0] in want]
    return mine if mine else rows


def gb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs if not os.path.islink(os.path.join(d, f))) / 2**30


def free_gb(path):
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free / 2**30


def pins():
    """(package, pinned version, installed version or None) for every `name==version` line of requirements.txt."""
    out = []
    for line in open(os.path.join(HERE, "requirements.txt")):
        m = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s#;]+)", line)
        if m:
            try:
                have = importlib.metadata.version(m.group(1))
            except importlib.metadata.PackageNotFoundError:
                have = None
            out.append((m.group(1), m.group(2), have))
    return out


def main():
    bad = []
    if not os.environ.get("HF_TOKEN") and os.environ.get("NO_UPLOAD") != "1":
        bad.append("HF_TOKEN is not set. Run: export HF_TOKEN=<the token you were given>")
    if os.environ.get("LP_SMOKE"):
        return bad, "smoke test"
    g = gpus()
    if not g:
        bad.append("nvidia-smi reports no GPU")
    busy = [r for r in g if r[1] > 2048]
    if busy and os.environ.get("BUSY_OK") != "1":
        for i, used, total in busy:
            bad.append(f"GPU {i} is already in use ({used / 1024:.0f} of {total / 1024:.0f} GiB)")
        bad.append("  free the GPUs first: `nvidia-smi` shows what holds them (this run in another terminal? a Vast vLLM template "
                   "starts `vllm serve` on every GPU: supervisorctl stop vllm; pkill -f 'vllm serve'). "
                   "To restrict the run: CUDA_VISIBLE_DEVICES=0,1. BUSY_OK=1 runs anyway.")
    base = os.environ.get("LP_BASE", os.path.abspath("work"))
    out = os.environ.get("OUT", os.path.abspath("out"))
    need = max(0.0, MODELS_GB - gb(os.path.join(base, "models"))) + 20
    free = min(free_gb(base), free_gb(out))
    if free < need and os.environ.get("DISK_OK") != "1":
        bad.append(f"only {free:.0f} GB free for {base} and {out}; about {need:.0f} GB are still needed "
                   f"(models {MODELS_GB} GB + outputs). DISK_OK=1 runs anyway.")
    env_hint = f"this is {sys.executable}; `bash setup.sh` makes .venv with the pinned set, and run.sh then uses it"
    for m in ("torch", "vllm", "transformers", "mistral_common", "pandas", "pyarrow", "huggingface_hub"):
        if importlib.util.find_spec(m) is None:
            bad.append(f"Python package {m} is missing ({env_hint})")
    if os.environ.get("PINS_OK") != "1":
        # a "+cu128" or "+cpu" build of the pinned version is the pinned version
        off = [f"{n} {have} (pinned: {want})" for n, want, have in pins() if have is not None and have.split("+")[0] != want]
        if off:
            bad.append(f"not the pinned package versions: {', '.join(off)} ({env_hint}). PINS_OK=1 runs anyway.")
    # torch compiles small GPU kernels the first time they are used (triton): that needs a C compiler and Python's own
    # C headers. Without them the first fine-tune dies an hour in, with "Python.h: No such file or directory".
    if not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
        bad.append(f"this Python has no C headers (Python.h), which torch needs to compile its GPU kernels ({env_hint}; "
                   "for a system Python instead: apt-get install python3.12-dev)")
    if not any(shutil.which(c) for c in (os.environ.get("CC") or "cc", "cc", "gcc", "clang")):
        bad.append("no C compiler (cc/gcc) on PATH, which torch needs to compile its GPU kernels: apt-get install gcc")
    if importlib.util.find_spec("torch") is not None:
        import torch
        if not torch.cuda.is_available():
            bad.append(f"torch {torch.__version__} (CUDA {torch.version.cuda}) cannot use the GPUs. "
                       "NVIDIA driver older than 580? See Troubleshooting in the README.")
    small = [r[0] for r in g if r[2] < 76000]
    if small:
        bad.append(f"GPU {','.join(small)} has less than 80 GB; this job needs 80 GB GPUs (the judge is a 24B model in bf16)")
    note = f"{len(g)} GPU(s), {free:.0f} GB free disk, python {sys.executable}"
    return bad, note


if __name__ == "__main__":
    problems, note = main()
    for line in problems:
        print(f"preflight: {line}")
    if problems:
        print("preflight: nothing was started.")
        sys.exit(1)
    print(f"preflight ok: {note}")
