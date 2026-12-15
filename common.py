"""Shared config, paths and helpers for gate 1 (matched-dose H2 replication)."""
import hashlib
import json
import os

BASE = os.environ.get("G1_BASE", os.path.abspath("work"))
MODELS, DATA = os.path.join(BASE, "models"), os.path.join(BASE, "data")
OUT = os.environ.get("G1_OUT", os.path.join(BASE, "out"))  # synced to HF by the runner

# repo ids + pinned revisions (None = resolved at download time and recorded in out/manifest/revisions.json)
REPOS = {
    "qwen3_8b": ("Qwen/Qwen3-8B", None),
    "olmo3_7b": ("allenai/Olmo-3-7B-Instruct", None),
    "granite33_8b": ("ibm-granite/granite-3.3-8b-instruct", None),
    "qwen3_1p7b": ("Qwen/Qwen3-1.7B-Base", None),
    "judge": ("mistralai/Mistral-Small-3.1-24B-Instruct-2503", "6422280d08bb8453a133c022ef110d6fdef41559"),
}
DATASETS = {
    "oasst2": "OpenAssistant/oasst2",
    "novelty-bench": "yimingzhang/novelty-bench",
    "infinite-chats-eval": "liweijiang/infinite-chats-eval",
}
TEACHERS = ["qwen3_8b", "olmo3_7b", "granite33_8b"]
ARMS = ["granite33_8b", "human"]
STUDENT = "qwen3_1p7b"
SEEDS = [0, 1, 2]
N_TRAIN = 895          # gate-0 dose (56 optimizer steps at batch 32, 2 epochs)
N_STEPS = 56
N_EVAL = 300
N_VAL = 60             # locked human-validation prompts
ORDER_FRAC = 0.10      # prompts re-clustered in reversed order


def model_path(key):
    if os.environ.get("G1_SMOKE"):
        return os.environ["G1_SMOKE_INSTRUCT"] if key in TEACHERS + ["judge"] else os.environ["G1_SMOKE_BASE"]
    return os.path.join(MODELS, key)


def plain_prompt(user_text):
    """Template shared by the student at SFT and eval time (unchanged from gate 0)."""
    return f"User: {user_text.strip()}\nAssistant:"


def hrank(tag, key):
    return hashlib.sha256(f"{tag}|{key}".encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
