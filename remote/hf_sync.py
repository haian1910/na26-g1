#!/usr/bin/env python3
"""Push a run's outputs to a private HF repo, from a machine we do not control.

Runs on the OPERATOR's machine. Token comes ONLY from the HF_TOKEN env var (never a file in the code repo).
  python hf_sync.py --repo OWNER/NAME --run RUN_ID --dir OUT_DIR            # one sync
  python hf_sync.py --repo ... --run ... --dir ... --every 900 --until-file OUT_DIR/DONE   # periodic until done
Files land under runs/<RUN_ID>/ in the repo. Checkpoints (>= --big-mb) are only pushed if --with-ckpt.
"""
import argparse, os, sys, time
from huggingface_hub import HfApi

def sync(api, a):
    ignore = ["*.tmp", "*.tmp/*", "__pycache__/*", "*.lock"]
    if not a.with_ckpt:
        ignore += ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "optimizer*", "global_step*/*"]
    api.upload_folder(repo_id=a.repo, repo_type=a.repo_type, folder_path=a.dir,
                      path_in_repo=f"runs/{a.run}", ignore_patterns=ignore,
                      commit_message=f"{a.run}: sync {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())}")
    print(f"[hf_sync] {time.strftime('%H:%M:%SZ', time.gmtime())} synced {a.dir} -> {a.repo}/runs/{a.run}", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True); p.add_argument("--run", required=True); p.add_argument("--dir", required=True)
    p.add_argument("--repo-type", default="model"); p.add_argument("--with-ckpt", action="store_true")
    p.add_argument("--every", type=int, default=0, help="seconds between syncs; 0 = once")
    p.add_argument("--until-file", default=None, help="stop after the sync that follows this file appearing")
    a = p.parse_args()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("[hf_sync] HF_TOKEN is not set; ask the owner for the run-scoped token")
    api = HfApi()
    while True:
        done = bool(a.until_file and os.path.exists(a.until_file))
        try:
            sync(api, a)
        except Exception as e:  # never kill the job because of an upload hiccup
            print(f"[hf_sync] sync failed (will retry): {type(e).__name__}: {e}", flush=True)
            if a.every == 0: sys.exit(1)
        if a.every == 0 or done: break
        time.sleep(a.every)

if __name__ == "__main__":
    main()
