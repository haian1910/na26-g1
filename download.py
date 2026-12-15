"""Download models and datasets from the HF Hub. First run resolves and records revisions in manifest/revisions.json;
every later (resumed) run downloads exactly those revisions, so inputs cannot drift between resumes."""
import json
import os
import sys

from huggingface_hub import HfApi, snapshot_download

from common import DATA, DATASETS, MODELS, OUT, REPOS, write_json

api = HfApi()
rp = os.path.join(OUT, "manifest", "revisions.json")
pinned = json.load(open(rp)) if os.path.exists(rp) else {}
revs = dict(pinned)
for name, repo in DATASETS.items():
    rev = pinned.get(repo) or api.dataset_info(repo).sha
    snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=os.path.join(DATA, name),
                      allow_patterns=["*.parquet", "*.json", "*.md"])
    revs[repo] = rev
    print(f"download: dataset {repo}@{rev[:10]}", flush=True)
keys = [] if "--data-only" in sys.argv else (sys.argv[1:] or list(REPOS))
for key in keys:
    repo, fixed = REPOS[key]
    rev = pinned.get(repo) or fixed or api.model_info(repo).sha
    if fixed and rev != fixed:
        sys.exit(f"download: {repo} pinned to {rev} but PLAN fixes {fixed}")
    pat = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*", "*.tiktoken"]
    if key == "judge":  # vLLM loads the mistral-format checkpoint (consolidated) + tekken tokenizer
        pat = ["params.json", "consolidated*.safetensors", "tekken.json", "*.json", "*.jinja"]
    snapshot_download(repo, revision=rev, local_dir=os.path.join(MODELS, key), allow_patterns=pat)
    revs[repo] = rev
    print(f"download: model {repo}@{rev[:10]}", flush=True)
write_json(rp, revs)
print(f"download: done ({'pinned from previous run' if pinned else 'revisions recorded'})")
