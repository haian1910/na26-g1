"""SFT prompt set (gate-0 rule, + preregistered reserve) and 300 fresh eval prompts with locked validation/order-check subsets."""
import glob
import json
import os
import random
import re

import pandas as pd

from common import DATA, N_EVAL, N_VAL, ORDER_FRAC, OUT, SEEDS, hrank, read_jsonl, write_json, write_jsonl


def parquets(name, sub=""):
    fs = sorted(glob.glob(os.path.join(DATA, name, "**", "*.parquet"), recursive=True))
    fs = [f for f in fs if sub in os.path.basename(f)]
    if not fs:
        raise FileNotFoundError(f"no parquet for {name}/{sub}")
    return fs


def oasst_order(seed=0):
    """Exactly gate-0 prep.sft_set before truncation: rows[:3000] = gate-0 SFT set, rows[3000:4000] = reserve."""
    files = [f for f in parquets("oasst2") if "train" in os.path.basename(f)]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    roots = df[(df.parent_id.isna()) & (df.lang == "en") & (df.role == "prompter")]
    best = df[(df.role == "assistant") & (df["rank"] == 0)].drop_duplicates("parent_id")
    m = roots.merge(best[["parent_id", "text"]], left_on="message_id", right_on="parent_id", suffixes=("", "_ans"))
    m = m[(m.text.str.len() < 2000) & (m.text_ans.str.len() < 4000)]
    rows = [{"id": f"oa-{r.message_id}", "prompt": r.text, "human": r.text_ans} for r in m.itertuples()]
    rows.sort(key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    return rows


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def grams(t, n=8):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


EN = set("the a an and or of to in on for with is are was be it this that you your i my me we can how what why "
         "please write give make about from as at by do does if not tell describe explain list create".split())
FOREIGN = set("el la los las del que por para una uno con como pero muy est une les des est pas avec pour dans qui "
              "der die das und nicht ist ein eine mit auf sie ich zu den dem o os um uma não com mais il di che non per "
              "sono della yang dan di ini itu untuk dengan tidak ada saya kamu bir ve bu".split())


def english(t):
    """ASCII-letter text that is not recognisably another Latin-script language (short English titles pass)."""
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 10 or sum(c.isascii() for c in letters) / len(letters) <= 0.95:
        return False
    w = norm(t).split()
    fh, eh = sum(x in FOREIGN for x in w), sum(x in EN for x in w)
    return not (fh >= 2 and fh > eh)


def put(path, obj):
    """First run writes; a resumed run must reproduce the identical object or stop (inputs must not drift)."""
    if os.path.exists(path):
        old = read_jsonl(path) if path.endswith(".jsonl") else json.load(open(path))
        if old != obj:
            raise SystemExit(f"prep: {path} would change on resume; refusing (inputs drifted)")
        return
    (write_jsonl if path.endswith(".jsonl") else write_json)(path, obj)


if __name__ == "__main__":
    rows = oasst_order(0)
    sft, reserve = rows[:3000], rows[3000:4000]
    put(os.path.join(OUT, "prompts", "sft.jsonl"), sft)
    put(os.path.join(OUT, "prompts", "reserve.jsonl"), reserve)
    # pilot eval prompts (gate 0) for dedup
    nb_c = pd.read_parquet(parquets("novelty-bench", "curated")[0])
    ic = pd.read_parquet(parquets("infinite-chats-eval")[0])
    old = [r["prompt"] for r in sft + reserve] + list(nb_c.prompt) + list(ic["query"])
    old_norm = {norm(t) for t in old}
    old_grams = set().union(*(grams(t) for t in old))
    wc = pd.read_parquet(parquets("novelty-bench", "wildchat")[0])
    cand, why, seen = [], {"non_english": 0, "exact_dup": 0, "ngram_dup": 0, "too_long": 0, "dup_within": 0}, set()
    for r in wc.itertuples():
        t = str(r.prompt)
        if not english(t):
            why["non_english"] += 1; continue
        if len(t) >= 2000:
            why["too_long"] += 1; continue
        if norm(t) in old_norm:
            why["exact_dup"] += 1; continue
        g = grams(t)
        if g and len(g & old_grams) / len(g) > 0.5:
            why["ngram_dup"] += 1; continue
        if norm(t) in seen:
            why["dup_within"] += 1; continue
        seen.add(norm(t))
        cand.append({"id": str(r.id), "prompt": t, "set": "nb_wildchat"})
    cand.sort(key=lambda r: hrank("gate1-eval", r["id"]))
    ev = cand[:N_EVAL]
    if len(ev) < N_EVAL:
        raise SystemExit(f"prep: only {len(ev)} eligible eval prompts < {N_EVAL}")
    ids = [r["id"] for r in ev]
    val = sorted(ids, key=lambda i: hrank("gate1-val", i))[:N_VAL]
    val_seed = {i: SEEDS[k % len(SEEDS)] for k, i in enumerate(sorted(val, key=lambda i: hrank("gate1-valseed", i)))}
    order = sorted(ids, key=lambda i: hrank("gate1-order", i))[:int(round(ORDER_FRAC * N_EVAL))]
    put(os.path.join(OUT, "prompts", "eval.jsonl"), ev)
    put(os.path.join(OUT, "prompts", "locked.json"), {"validation": val_seed, "order_check": order})
    write_json(os.path.join(OUT, "manifest", "prep.json"), {"sft": len(sft), "reserve": len(reserve),
               "wildchat_total": len(wc), "eval_candidates": len(cand), "dropped": why, "eval": len(ev)})
    print(f"prep: sft={len(sft)} reserve={len(reserve)} eval={len(ev)} (cands {len(cand)}, dropped {why}) val={len(val)} order={len(order)}")
