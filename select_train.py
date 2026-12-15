"""Matched-dose training set (PLAN.md): gate-0 eligibility (all 3 teachers have >=1 complete sample), rank by
sha256("gate1|" + id), take N_TRAIN that encode; fill missing slots from the preregistered reserve with the same rule.
Then materialise the exact training records of BOTH arms once (before any SFT worker starts).
Exit 3 = reserve sampling needed (all 3 teachers), 4 = still short after reserve, 5 = arms not matched."""
import argparse
import os

from transformers import AutoTokenizer

from common import ARMS, N_TRAIN, OUT, STUDENT, TEACHERS, hrank, model_path, plain_prompt, read_jsonl, sha_file, write_json, write_jsonl


def complete(r):
    return any(x != "length" and t for t, x in zip(r["samples"], r["finish"]))


def eligible(pool):
    ok, per = None, {}
    for k in TEACHERS:
        ids = {r["id"] for r in read_jsonl(os.path.join(OUT, "teacher", f"{k}.{pool}.jsonl")) if complete(r)}
        per[k] = len(ids)
        ok = ids if ok is None else ok & ids
    return ok, per


def encodable(rows, tok, max_len=1024):  # gate-0 sft.encode drops prompts longer than 3/4 max_len
    return {r["id"] for r in rows if len(tok(plain_prompt(r["prompt"]), add_special_tokens=False)["input_ids"]) <= max_len * 3 // 4}


def first_complete(pool):  # gate-0 rule: the first complete (not length-truncated) teacher sample is the training answer
    out = {}
    for g in read_jsonl(os.path.join(OUT, "teacher", f"granite33_8b.{pool}.jsonl")):
        for t, f in zip(g["samples"], g["finish"]):
            if f != "length" and t:
                out[g["id"]] = t
                break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_TRAIN)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(model_path(STUDENT))
    rows = {r["id"]: r for p in ("sft", "reserve") for r in read_jsonl(os.path.join(OUT, "prompts", f"{p}.jsonl"))}
    main = read_jsonl(os.path.join(OUT, "prompts", "sft.jsonl"))
    elig, per = eligible("sft")
    enc = encodable(main, tok)
    pool = sorted(elig & enc, key=lambda i: hrank("gate1", i))
    gran = {r["id"] for r in read_jsonl(os.path.join(OUT, "teacher", "granite33_8b.sft.jsonl")) if complete(r)}
    rep = {"main_eligible_per_teacher": per, "main_eligible_all3": len(elig), "main_eligible_encodable": len(pool),
           "granite_eligible_pool": sorted(gran & enc)}  # saved for a later dose experiment
    chosen, used_reserve, answers = pool[: a.n], 0, first_complete("sft")
    if len(chosen) < a.n:
        if not all(os.path.exists(os.path.join(OUT, "teacher", f"{k}.reserve.jsonl")) for k in TEACHERS):
            write_json(os.path.join(OUT, "manifest", "train_select.json"), rep)
            print(f"select: only {len(chosen)} < {a.n} in main pool; reserve sampling needed")
            raise SystemExit(3)
        res_rows = read_jsonl(os.path.join(OUT, "prompts", "reserve.jsonl"))
        relig, rper = eligible("reserve")
        rpool = sorted(relig & encodable(res_rows, tok), key=lambda i: hrank("gate1", i))
        need = a.n - len(chosen)
        chosen += rpool[:need]
        used_reserve = min(need, len(rpool))
        answers.update(first_complete("reserve"))
        rep.update({"reserve_eligible_per_teacher": rper, "reserve_eligible_encodable": len(rpool)})
    rep.update({"n_train": len(chosen), "from_reserve": used_reserve, "ids": chosen})
    write_json(os.path.join(OUT, "manifest", "train_select.json"), rep)
    if len(chosen) < a.n:
        print(f"select: STILL SHORT {len(chosen)} < {a.n} after reserve; stop before SFT")
        raise SystemExit(4)
    recs = {"human": [{"id": i, "prompt": rows[i]["prompt"], "answer": rows[i]["human"]} for i in chosen],
            "granite33_8b": [{"id": i, "prompt": rows[i]["prompt"], "answer": answers.get(i)} for i in chosen]}
    if any(not r["answer"] for v in recs.values() for r in v) or [r["id"] for r in recs[ARMS[0]]] != [r["id"] for r in recs[ARMS[1]]]:
        print("select: arms not matched (missing answer or id order differs)")
        raise SystemExit(5)
    write_json(os.path.join(OUT, "prompts", "train_ids.json"), chosen)
    for arm, v in recs.items():
        p = os.path.join(OUT, "manifest", f"train_records_{arm}.jsonl")
        if os.path.exists(p):  # resume: must be byte-identical
            if read_jsonl(p) != v:
                print(f"select: existing {p} differs from the recomputed records; refusing to continue")
                raise SystemExit(5)
        else:
            write_jsonl(p, v)
    print(f"select: {len(chosen)} train ids (reserve {used_reserve}); main eligible {len(elig)} per teacher {per}; "
          f"ids sha256 {sha_file(os.path.join(OUT, 'prompts', 'train_ids.json'))[:16]}")
