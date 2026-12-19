"""Download the pinned checkpoints and datasets (common.MODEL_REPOS / DATASETS; ProtoQA and EntityQuestions are fetched
by prep.py from their pinned sources). Every revision is fixed in code, so a resumed run cannot drift.
  download.py                 data + ouro26 + ouro14
  download.py judge           only the judge weights (the queue fetches them in the background)
  download.py --data-only     only the datasets"""
import os
import sys

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
from huggingface_hub import snapshot_download

from common import DATA, DATASETS, MODEL_REPOS, MODELS, OUT, write_json


def main(argv):
    data_only = "--data-only" in argv
    keys = [a for a in argv if not a.startswith("--")]
    if set(keys) - set(MODEL_REPOS):
        sys.exit(f"download: unknown model key in {keys}")
    if not keys and not data_only:
        keys = ["ouro26", "ouro14"]
    revs = {}
    if not keys or data_only or set(keys) != {"judge"}:
        for name, (repo, rev, pat) in DATASETS.items():
            snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=os.path.join(DATA, name), allow_patterns=pat)
            revs[repo] = rev
            print(f"download: dataset {repo}@{rev[:10]}", flush=True)
    if not data_only:
        for k in keys:
            repo, rev = MODEL_REPOS[k]
            pat = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "vocab.json", "merges.txt", "*.py"]
            if k == "judge":
                pat = ["params.json", "consolidated*.safetensors", "tekken.json", "*.json", "*.jinja"]
            snapshot_download(repo, revision=rev, local_dir=os.path.join(MODELS, k), allow_patterns=pat, max_workers=16)
            revs[repo] = rev
            print(f"download: model {repo}@{rev[:10]}", flush=True)
    p = os.path.join(OUT, "manifest", f"download_{'_'.join(keys) or 'data'}.json")
    write_json(p, revs)


if __name__ == "__main__":
    main(sys.argv[1:])
