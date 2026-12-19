"""Gate-1 prompt rules, copied unchanged from ../prep.py of NA_ARR_JAN @5392095 (English filter, normalisation,
8-gram overlap, OASST2 order), so that the 300 new WildChat prompts follow the same eligibility rules and exclude
gate 1's 300 eval prompts."""
import os
import random
import re

import pandas as pd


def oasst_order(files, seed=0):
    files = [f for f in files if "train" in os.path.basename(f)]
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
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 10 or sum(c.isascii() for c in letters) / len(letters) <= 0.95:
        return False
    w = norm(t).split()
    fh, eh = sum(x in FOREIGN for x in w), sum(x in EN for x in w)
    return not (fh >= 2 and fh > eh)
