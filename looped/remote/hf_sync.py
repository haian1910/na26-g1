#!/usr/bin/env python3
"""Push a run's outputs to a private HF repo, from a machine we do not control.

Runs on the OPERATOR's machine. Token comes ONLY from the HF_TOKEN env var (never a file in the code repo).
  python hf_sync.py --repo OWNER/NAME --run RUN_ID --dir OUT_DIR                              # one sync
  python hf_sync.py --repo ... --run ... --dir ... --verify                                   # one sync, then check every file arrived
  python hf_sync.py --repo ... --run ... --dir ... --every 900 --until-file OUT_DIR/DONE      # periodic until done
Files land under runs/<RUN_ID>/ in the repo. Checkpoints are only pushed if --with-ckpt.
The periodic mode leaves within a second or two of the --until-file appearing (after one last sync), and also when
the process that started it is gone, so it neither holds a finished machine nor outlives a killed run.
"""
import argparse, os, sys, time
from huggingface_hub import HfApi
from huggingface_hub.utils import filter_repo_objects

SELF_LOG = "logs/hf_sync.log"  # where the runner sends this script's output; it grows while we upload it


def ignored(a):
    # *.partIofN: one GPU's share of a split step; the merged file is what counts
    pats = ["*.tmp", "*.tmp/*", "__pycache__/*", "*.lock", ".job.pgid", "*.part[0-9]*of[0-9]*"]
    if not a.with_ckpt:
        pats += ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt", "optimizer*", "global_step*/*"]
    return pats


def sync(api, a):
    api.upload_folder(repo_id=a.repo, repo_type=a.repo_type, folder_path=a.dir,
                      path_in_repo=f"runs/{a.run}", ignore_patterns=ignored(a),
                      commit_message=f"{a.run}: sync {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())}")
    print(f"[hf_sync] {time.strftime('%H:%M:%SZ', time.gmtime())} synced {a.dir} -> {a.repo}/runs/{a.run}", flush=True)


def verify(api, a):
    """True if every local file (same filter as the upload) is on the hub with the same size."""
    local = {}
    for d, _, files in os.walk(a.dir):
        for f in files:
            p = os.path.join(d, f)
            local[os.path.relpath(p, a.dir).replace(os.sep, "/")] = os.path.getsize(p)
    want = [k for k in filter_repo_objects(sorted(local), ignore_patterns=ignored(a)) if k != SELF_LOG]
    base = f"runs/{a.run}"
    remote = {x.path[len(base) + 1:]: x.size for x in api.list_repo_tree(a.repo, path_in_repo=base, recursive=True, repo_type=a.repo_type)
              if getattr(x, "size", None) is not None}
    bad = [k for k in want if remote.get(k) != local[k]]
    for k in bad[:20]:
        print(f"[hf_sync] NOT on the hub: {k} (local {local[k]} bytes, hub {remote.get(k, 'missing')})", flush=True)
    if bad:
        print(f"[hf_sync] {len(bad)} of {len(want)} files are missing or differ on {a.repo}/{base}", flush=True)
        return False
    print(f"[hf_sync] verified {len(want)} files on {a.repo}/{base}", flush=True)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True); p.add_argument("--run", required=True); p.add_argument("--dir", required=True)
    p.add_argument("--repo-type", default="model"); p.add_argument("--with-ckpt", action="store_true")
    p.add_argument("--every", type=int, default=0, help="seconds between syncs; 0 = once")
    p.add_argument("--until-file", default=None, help="stop after the sync that follows this file appearing")
    p.add_argument("--verify", action="store_true", help="with one sync: exit 1 unless every file is on the hub with the right size")
    a = p.parse_args()
    if not os.environ.get("HF_TOKEN"):
        sys.exit("[hf_sync] HF_TOKEN is not set; ask the owner for the run-scoped token")
    api = HfApi()
    parent = os.getppid()
    over = lambda: bool(a.until_file and os.path.exists(a.until_file)) or os.getppid() != parent
    while True:
        last = over()
        try:
            sync(api, a)
            ok = verify(api, a) if a.verify and a.every == 0 else True
        except Exception as e:  # never kill the job because of an upload hiccup
            ok = False
            print(f"[hf_sync] sync failed{' (will retry)' if a.every else ''}: {type(e).__name__}: {e}", flush=True)
        if a.every == 0:
            sys.exit(0 if ok else 1)
        if last:
            break
        end = time.time() + a.every
        while time.time() < end and not over():
            time.sleep(1)

if __name__ == "__main__":
    main()
