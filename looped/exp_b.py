"""Experiment B (notes/advisor_slate_v0.md §3, §6B): paired decoding cells.
  python exp_b.py --model ouro26 --set protoqa|protoqa_crowd|wildchat|curated --reps 0-3 [--cells c1,c2]
Each (question, cell, replicate) is one PAIR = two rows (arm 0, arm 1) decoded together. Stream namespaces:
  ns_pair = slate19|<B-short|B-open|B-confirm>|<model>|<qid>|<cell>|<rep>;  ns_row = ns_pair|arm<a>.
Short sets: question + " Give one short answer only.", 12 tokens, stop at EOS/<|im_end|>/newline.
Open sets : native chat prompt verbatim, 384 tokens, stop at EOS/<|im_end|>.
Outputs (raw only, §6C): OUT/B/<model>/<set>/<cell>.r<reps>.jsonl ; curated -> OUT/sealed/B/<model>/curated/..."""
import argparse
import os
import time

import torch

from common import (B_CELLS_OPEN, B_CELLS_SHORT, B_COUPLE_H, B_OPEN_MAX_NEW, B_SHORT_MAX_NEW, B_SUFFIX, B_TOP_P, HERE, OUT,
                    RUNV, STOP_IDS, chat_ids, check_tour, finalize, load_tok, model_path, out_ok, read_jsonl, write_jsonl)

SETS = {  # set -> (prompt file, namespace tag, short?, sealed?)
    "protoqa": ("protoqa_scraped.jsonl", "B-short", True, False),
    "protoqa_crowd": ("protoqa_crowd.jsonl", "B-short", True, False),
    "wildchat": ("wildchat300.jsonl", "B-open", False, False),
    "curated": ("nb_curated.jsonl", "B-confirm", False, True),
}


def parse_reps(s):
    a, b = (s.split("-") + [s])[:2]
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--reps", required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    fname, tag, short, sealed = SETS[a.set]
    cells = a.cells.split(",") if a.cells else (B_CELLS_SHORT if short else B_CELLS_OPEN)
    reps = parse_reps(a.reps)
    qs = read_jsonl(os.path.join(OUT, "prompts", fname))
    if a.limit:
        qs = qs[:a.limit]
    od = os.path.join(OUT, "sealed" if sealed else "", "B", a.model, a.set)
    os.makedirs(od, exist_ok=True)
    path = lambda c: os.path.join(od, f"{c}.r{reps[0]}-{reps[-1]}.jsonl")
    tour_file = os.path.join(HERE, "tours", f"{a.model}.npy")
    inputs = lambda c: [os.path.join(OUT, "prompts", fname)] + ([tour_file] if c == "dast" else [])
    args = vars(a)
    todo = [c for c in cells if not out_ok(path(c), inputs(c), args)]
    if not todo:
        log(f"exp_b: {a.model} {a.set} reps {a.reps}: all cells valid")
        return
    from engine import Engine
    from samplers import make_b
    tours = torch.from_numpy(check_tour(a.model).astype("int64")) if "dast" in todo else None
    dt = torch.bfloat16 if a.device != "cpu" else torch.float32
    eng = Engine(model_path(a.model), device=a.device, dtype=dt, log=log)
    tok = load_tok(model_path(a.model))
    nl = [i for i in range(len(tok)) if "\n" in tok.decode([i])] if short else []
    stops = set(STOP_IDS) | set(nl)
    max_new = B_SHORT_MAX_NEW if short else B_OPEN_MAX_NEW
    base = [chat_ids(tok, (q["question"] + " " + B_SUFFIX) if short else q["prompt"]) for q in qs]
    qid = lambda q: q.get("qid") or q["id"]
    for c in todo:
        prompts, meta, keys = [], [], []
        for qi, q in enumerate(qs):
            for r in reps:
                ns = f"{RUNV}|{tag}|{a.model}|{qid(q)}|{c}|{r}"
                for arm in (0, 1):
                    prompts.append(base[qi])
                    meta.append({"ns_pair": ns, "ns_row": f"{ns}|arm{arm}", "arm": arm})
                    keys.append((qid(q), r, arm))
        ch = make_b(c, meta, tours=tours, horizon=B_COUPLE_H, top_p=B_TOP_P)
        t0 = time.time()
        res = eng.generate(prompts, max_new, ch, loops_needed=ch.loops, stop_ids=STOP_IDS, stop_tokens_extra=nl, unit=2,
                           progress_every=20)
        sec = time.time() - t0
        if len(res) != len(keys) or any(x is None for x in res) or len(set(keys)) != len(keys):
            raise SystemExit(f"exp_b: {c}: incomplete or duplicated rows")
        rows = []
        for (q_id, r, arm), m, x in zip(keys, meta, res):
            ids = x["ids"][:-1] if x["ids"] and x["ids"][-1] in stops else x["ids"]
            rows.append({"qid": q_id, "rep": r, "arm": arm, "ns_pair": m["ns_pair"], "ids": x["ids"],
                         "text": tok.decode(ids), "finish": x["finish"], "n_new": x["n_new"]})
        write_jsonl(path(c), rows)
        finalize(path(c), inputs(c), args, rows=len(rows), sec=round(sec, 1), sampler_stats=ch.stats,
                 gen_tokens=int(sum(x["n_new"] for x in res)))
        log(f"exp_b: {a.model} {a.set} {c} reps {a.reps}: {len(rows)} rows {sec:.0f}s")


if __name__ == "__main__":
    main()
