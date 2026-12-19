"""Experiment A (notes/advisor_slate_v0.md §2, §6A): candidate generation and teacher-forced scoring.
  python exp_a.py --model ouro26 --set popqa --stage gen|score
gen   : greedy at fixed depths 2,3,4 (only that many loops executed) and LoopCD (expert loop 4, amateur loop 1),
        16 new tokens, stop at EOS/<|im_end|>/any newline token. Raw ids and text of every source are saved.
score : every distinct raw candidate (token sequence without the stop token) is teacher-forced after its own
        question and after 4 same-relation + 4 different-relation PopQA development donor questions (9 contexts),
        same chat template and suffix; mean answer-token log p at EVERY loop (fp32) + mean exit pdf.
Outputs (no accuracy or comparisons are computed here, §6C):
  popqa   -> OUT/A/<model>/popqa_{dev,test}_{gen,score}.jsonl
  entityq -> OUT/sealed/A/<model>/entityq_{gen,score}.jsonl  (sealed confirmation)"""
import argparse
import os
import time

from common import (A_DEPTHS, A_LOOPCD, A_MAX_NEW, A_SUFFIX, OUT, STOP_IDS, chat_ids, finalize, load_tok, model_path,
                    out_ok, read_jsonl, write_jsonl)


def out_dir(model, dset):
    return os.path.join(OUT, "sealed", "A", model) if dset == "entityq" else os.path.join(OUT, "A", model)


def newline_ids(tok):
    return [i for i in range(len(tok)) if "\n" in tok.decode([i])]


def strip_stop(ids, stops):
    return ids[:-1] if ids and ids[-1] in stops else ids


def gen(eng, tok, qs, log):
    from samplers import Greedy, LoopCD
    nl = newline_ids(tok)
    stops = set(STOP_IDS) | set(nl)
    prompts = [chat_ids(tok, q["question"] + " " + A_SUFFIX) for q in qs]
    res = {}
    for d in A_DEPTHS:
        t0 = time.time()
        res[f"d{d}"] = eng.generate(prompts, A_MAX_NEW, Greedy(d), loops_needed=(d,), stop_ids=STOP_IDS,
                                    stop_tokens_extra=nl, n_loops=d)
        log(f"exp_a gen depth {d}: {len(prompts)} rows {time.time() - t0:.0f}s")
    t0 = time.time()
    lc = A_LOOPCD
    res["loopcd"] = eng.generate(prompts, A_MAX_NEW, LoopCD(4, lc["amateur_loop"], lc["lam"], lc["alpha"]),
                                 loops_needed=(lc["amateur_loop"], 4), stop_ids=STOP_IDS, stop_tokens_extra=nl)
    log(f"exp_a gen loopcd: {time.time() - t0:.0f}s")
    rows = []
    for i, q in enumerate(qs):
        c = {}
        for src, r in res.items():
            ids = strip_stop(r[i]["ids"], stops)
            c[src] = {"ids": r[i]["ids"], "text": tok.decode(ids), "finish": r[i]["finish"], "n_new": r[i]["n_new"]}
        rows.append({"qid": q["qid"], "prompt_len": len(prompts[i]), "cand": c})
    return rows


def score(eng, tok, qs, gen_rows, pq_by_id, log):
    nl = newline_ids(tok)
    stops = set(STOP_IDS) | set(nl)
    ctx_prompt = {}

    def prompt_of(qid, text):
        if qid not in ctx_prompt:
            ctx_prompt[qid] = chat_ids(tok, text + " " + A_SUFFIX)
        return ctx_prompt[qid]

    by_q = {r["qid"]: r for r in gen_rows}
    plan, uniq = [], {}
    for q in qs:
        g = by_q[q["qid"]]
        cands = []
        for src in ("d4", "d3", "d2", "loopcd"):  # source order = tie-break order of §2
            ids = tuple(strip_stop(g["cand"][src]["ids"], stops))
            hit = next((c for c in cands if c["ids"] == ids), None)
            if hit:
                hit["sources"].append(src)
            else:
                cands.append({"ids": ids, "sources": [src]})
        ctxs = [(q["qid"], q["question"])] + [(d, pq_by_id[d]["question"]) for d in q["donors"]] + \
               [(d, pq_by_id[d]["question"]) for d in q["donors_wrongrel"]]
        roles = ["self"] + ["donor"] * len(q["donors"]) + ["wrongrel"] * len(q["donors_wrongrel"])
        for c in cands:
            c["ctx"] = []
            for (cid, text), role in zip(ctxs, roles):
                key = (cid, c["ids"])
                if c["ids"] and key not in uniq:
                    uniq[key] = len(uniq)
                c["ctx"].append({"ctx_qid": cid, "role": role, "k": uniq.get(key)})
        plan.append((q["qid"], cands))
    items = [None] * len(uniq)
    for (cid, ids), k in uniq.items():
        text = by_ctx_text(cid, qs, pq_by_id)
        items[k] = (prompt_of(cid, text), list(ids))
    t0 = time.time()
    sc = eng.score(items)
    log(f"exp_a score: {len(items)} unique (context, candidate) items {time.time() - t0:.0f}s")
    rows = []
    for qid, cands in plan:
        out = []
        for c in cands:
            out.append({"ids": list(c["ids"]), "text": tok.decode(list(c["ids"])), "n_tok": len(c["ids"]),
                        "sources": c["sources"],
                        "ctx": [{"ctx_qid": x["ctx_qid"], "role": x["role"],
                                 **(sc[x["k"]] if x["k"] is not None else {"lp": None, "pdf": None})} for x in c["ctx"]]})
        rows.append({"qid": qid, "cands": out})
    return rows, len(items)


_TEXT = {}


def by_ctx_text(cid, qs, pq_by_id):
    if not _TEXT:
        for q in qs:
            _TEXT[q["qid"]] = q["question"]
    return _TEXT.get(cid) or pq_by_id[cid]["question"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", required=True, choices=["popqa", "entityq"])
    ap.add_argument("--stage", required=True, choices=["gen", "score"])
    ap.add_argument("--limit", type=int, default=0)  # smoke tests only
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    from engine import Engine
    import torch
    pq = read_jsonl(os.path.join(OUT, "prompts", "popqa.jsonl"))
    pq_by_id = {q["qid"]: q for q in pq}
    if a.set == "popqa":
        parts = {"dev": [q for q in pq if q["split"] == "dev"], "test": [q for q in pq if q["split"] == "test"]}
    else:
        parts = {"": read_jsonl(os.path.join(OUT, "prompts", "entityq.jsonl"))}
    if a.limit:
        parts = {k: v[:a.limit] for k, v in parts.items()}
    od = out_dir(a.model, a.set)
    name = lambda part, st: os.path.join(od, f"{a.set}{'_' + part if part else ''}_{st}.jsonl")
    pfiles = [os.path.join(OUT, "prompts", "popqa.jsonl")] + ([os.path.join(OUT, "prompts", "entityq.jsonl")] if a.set == "entityq" else [])
    inputs = lambda part: pfiles + ([name(part, "gen")] if a.stage == "score" else [])
    args = vars(a)
    for p in parts:
        if a.stage == "score" and not os.path.exists(name(p, "gen")):
            raise SystemExit(f"exp_a: missing generation {name(p, 'gen')}")
    todo = [p for p in parts if not out_ok(name(p, a.stage), inputs(p), args)]
    if not todo:
        print(f"exp_a: {a.model} {a.set} {a.stage}: all outputs valid", flush=True)
        return
    dt = torch.bfloat16 if a.device != "cpu" else torch.float32
    eng = Engine(model_path(a.model), device=a.device, dtype=dt, log=log)
    tok = load_tok(model_path(a.model))
    for p in todo:
        t0 = time.time()
        if a.stage == "gen":
            rows = gen(eng, tok, parts[p], log)
            if [r["qid"] for r in rows] != [q["qid"] for q in parts[p]]:
                raise SystemExit("exp_a: generation rows do not match the question list")
            write_jsonl(name(p, "gen"), rows)
            n, extra = len(rows), {}
        else:
            g = read_jsonl(name(p, "gen"))
            if [r["qid"] for r in g] != [q["qid"] for q in parts[p]]:
                raise SystemExit("exp_a: generation file does not match the question list")
            rows, n_items = score(eng, tok, parts[p], g, pq_by_id, log)
            if [r["qid"] for r in rows] != [q["qid"] for q in parts[p]]:
                raise SystemExit("exp_a: score rows do not match the question list")
            write_jsonl(name(p, "score"), rows)
            n, extra = len(rows), {"unique_items": n_items}
        finalize(name(p, a.stage), inputs(p), args, rows=n, sec=round(time.time() - t0, 1), **extra)
        print(f"exp_a: {a.model} {a.set}{'_' + p if p else ''} {a.stage} rows={n} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
