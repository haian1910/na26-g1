"""Deterministic inputs for experiments A and B (frozen in notes/advisor_slate_v0.md §§2-3).
  popqa      -> OUT/prompts/popqa.jsonl  (12,479 filtered questions, dev/test split, head/tail, donors)
  protoqa    -> OUT/prompts/protoqa_scraped.jsonl, protoqa_crowd.jsonl
  wildchat   -> OUT/prompts/wildchat300.jsonl (300 unused NB-WildChat prompts; gate-1 rules, prior 300 excluded)
  entityq    -> OUT/prompts/entityq.jsonl (4,701 EntityQuestions transfer questions, PopQA-dev donors; §6A, sealed)
  curated    -> OUT/prompts/nb_curated.jsonl (NoveltyBench curated 100; §6B, sealed)
Each output's sha256 is written to OUT/manifest/prep.json; a resumed run must reproduce identical objects.
EXPECT holds digests computed by the owner before handoff: a mismatch stops the job (inputs drifted)."""
import csv
import glob
import json
import os
import re
import sys
import urllib.request

from common import (DATA, OUT, PROTOQA_COMMIT, PROTOQA_FILES, RUNV, B_OPEN_N, h, hint, read_jsonl, sha_file, sha_obj,
                    write_json, write_jsonl)

EXPECT = {  # sha_obj(rows) from the owner's local run 2026-12-19 (counts match notes/advisor_slate_v0.md); mismatch stops the job
    "entityq.jsonl": "9b0663120ca81b96f28d70fc0c490e1b21b38d48f1e730fa40e23d0338a46204",
    "nb_curated.jsonl": "3d04ab52ca22ab987acec9e854b7c61f9a31529f92b64970c1cebb7a68e73a5c",
    "popqa.jsonl": "4431ad99110cadf8af75485e861df40e6c3069e39a5b967f10193d27cd63c52c",
    "protoqa_crowd.jsonl": "b33c280bc8191c2967cf6793c33c458d4e0e51fa3383dbd78fdc45a0767302cb",
    "protoqa_scraped.jsonl": "1eaf9324c606435d4a76c928c28a2da381cd5ef62f0f85b1cc09b2491f7dddda",
    "wildchat300.jsonl": "06bc34dc315585013bd6a008cdc9bbd20c9bfbe6aa43f92f32544dd702316b66",
}
csv.field_size_limit(1 << 24)


def put(name, rows):
    path = os.path.join(OUT, "prompts", name)
    if os.path.exists(path):
        if read_jsonl(path) != rows:
            raise SystemExit(f"prep: {path} would change on resume; refusing (inputs drifted)")
    else:
        write_jsonl(path, rows)
    d = sha_obj(rows)
    if name not in EXPECT:
        raise SystemExit(f"prep: no pinned digest for {name}")
    if EXPECT[name] != d:
        raise SystemExit(f"prep: {name} digest {d[:16]} != expected {EXPECT[name][:16]} (inputs drifted)")
    return d


# ------------------------------------------------------------------ PopQA (§2)
def qnorm(q):
    return re.sub(r"\s+", " ", q.casefold()).strip()


def popqa():
    path = glob.glob(os.path.join(DATA, "popqa", "**", "test.tsv"), recursive=True)[0]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    groups, order = {}, []
    for r in rows:
        k = qnorm(r["question"])
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(r)
    qs, rejected = [], 0
    for k in order:
        g = groups[k]
        if len({(r["subj_id"], r["prop"]) for r in g}) > 1:
            rejected += 1
            continue
        first = g[0]
        ans = []
        for r in g:
            for a in json.loads(r["possible_answers"]):
                if a not in ans:
                    ans.append(a)
        qs.append({"qid": first["id"], "question": first["question"], "subj": first["subj"], "subj_id": first["subj_id"],
                   "prop": first["prop"], "obj": first["obj"], "s_pop": int(first["s_pop"]), "o_pop": int(first["o_pop"]),
                   "answers": ans, "split": "dev" if hint(RUNV, first["subj_id"]) % 10 in (0, 1) else "test",
                   "n_rows": len(g)})
    # head / tail within relation over ALL retained questions (before the split), sorted by (s_pop, subj_id),
    # stable TSV order; bottom / top floor(n/3) per relation
    for prop in sorted({q["prop"] for q in qs}):
        sub = sorted([q for q in qs if q["prop"] == prop], key=lambda q: (q["s_pop"], int(q["subj_id"])))
        n3 = len(sub) // 3
        for i, q in enumerate(sub):
            q["pop_bin"] = "tail" if i < n3 else ("head" if i >= len(sub) - n3 else "mid")
    # donors: development subjects only, first representative per subject (TSV order of retained questions)
    dev_first = {}  # (prop, subj_id) -> question
    for q in qs:
        if q["split"] == "dev":
            dev_first.setdefault((q["prop"], q["subj_id"]), q)
    dev_by_prop = {}
    for (prop, sid), q in dev_first.items():
        dev_by_prop.setdefault(prop, []).append(q)
    dev_subj_any = {}  # subj_id -> list of (prop, question) in TSV order, for the wrong-relation control
    for q in qs:
        if q["split"] == "dev":
            dev_subj_any.setdefault(q["subj_id"], []).append(q)
    from common import A_N_DONORS
    for q in qs:
        same = [d for d in dev_by_prop[q["prop"]] if d["subj_id"] != q["subj_id"]]
        same.sort(key=lambda d: h("donor", q["qid"], d["subj_id"]))
        q["donors"] = [d["qid"] for d in same[:A_N_DONORS]]
        other = []
        for sid, lst in dev_subj_any.items():
            if sid == q["subj_id"]:
                continue
            cand = [d for d in lst if d["prop"] != q["prop"]]
            if cand:
                other.append(cand[0])
        other.sort(key=lambda d: h("donor", q["qid"], d["subj_id"]))
        q["donors_wrongrel"] = [d["qid"] for d in other[:A_N_DONORS]]
    stats = {"tsv_rows": len(rows), "groups": len(order), "rejected_multi_tuple": rejected, "questions": len(qs),
             "dev": sum(q["split"] == "dev" for q in qs), "test": sum(q["split"] == "test" for q in qs),
             "test_tail": sum(q["split"] == "test" and q["pop_bin"] == "tail" for q in qs),
             "test_head": sum(q["split"] == "test" and q["pop_bin"] == "head" for q in qs),
             "short_donor_lists": sum(len(q["donors"]) < A_N_DONORS for q in qs),
             "tsv_sha256": sha_file(path)}
    return qs, stats


# ------------------------------------------------------------------ ProtoQA (§3)
def protoqa():
    out = {}
    d = os.path.join(DATA, "protoqa")
    os.makedirs(d, exist_ok=True)
    for f, sha in PROTOQA_FILES.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            url = f"https://raw.githubusercontent.com/iesl/protoqa-data/{PROTOQA_COMMIT}/data/dev/{f}"
            urllib.request.urlretrieve(url, p + ".tmp")
            os.replace(p + ".tmp", p)
        if sha_file(p) != sha:
            raise SystemExit(f"prep: {f} sha256 mismatch")
        rows = []
        for r in read_jsonl(p):
            rows.append({"qid": r["metadata"]["id"], "question": r["question"]["original"].strip(),
                         "clusters": {k: {"count": v["count"], "answers": v["answers"]} for k, v in r["answers"]["clusters"].items()}})
        out[f] = rows
    return out["dev.scraped.jsonl"], out["dev.crowdsourced.jsonl"]


# ------------------------------------------------------------------ WildChat (§3 open-ended): gate-1 rules
def wildchat():
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gate1_rules import english, grams, norm, oasst_order
    def pq(name, sub=""):
        fs = sorted(f for f in glob.glob(os.path.join(DATA, name, "**", "*.parquet"), recursive=True) if sub in os.path.basename(f))
        if not fs:
            raise FileNotFoundError(f"no parquet for {name}/{sub}")
        return fs
    rows = oasst_order(pq("oasst2"), 0)
    sft, reserve = rows[:3000], rows[3000:4000]
    nb_c = pd.read_parquet(pq("novelty-bench", "curated")[0])
    ic = pd.read_parquet(pq("infinite-chats-eval")[0])
    old = [r["prompt"] for r in sft + reserve] + list(nb_c.prompt) + list(ic["query"])
    old_norm = {norm(t) for t in old}
    old_grams = set().union(*(grams(t) for t in old))
    wc = pd.read_parquet(pq("novelty-bench", "wildchat")[0])
    cand, seen = [], set()
    for r in wc.itertuples():
        t = str(r.prompt)
        if not english(t) or len(t) >= 2000 or norm(t) in old_norm:
            continue
        g = grams(t)
        if g and len(g & old_grams) / len(g) > 0.5:
            continue
        if norm(t) in seen:
            continue
        seen.add(norm(t))
        cand.append({"id": str(r.id), "prompt": t})
    cand.sort(key=lambda r: h("gate1-eval", r["id"]))
    prior = {r["id"] for r in cand[:300]}  # gate-1 eval set (its first 300 by the gate-1 hash)
    rest = [r for r in cand if r["id"] not in prior]
    rest.sort(key=lambda r: h(RUNV, r["id"]))
    if len(rest) < B_OPEN_N:
        raise SystemExit(f"prep: only {len(rest)} unused WildChat prompts")
    return rest[:B_OPEN_N], {"wildchat_total": len(wc), "eligible": len(cand), "prior_excluded": len(prior)}


# ------------------------------------------------------------------ EntityQuestions transfer (§6A)
EQ_URL = "https://nlp.cs.princeton.edu/projects/entity-questions/dataset.zip"
EQ_SHA = "015eb64a12fa2f9b2f95d2c78bba69779e0d200dbbd4b0772f3ce57bc00da9c5"
EQ_IDS_SHA = "732f691963153d945e6f9476d61ed5f99ed6ddaee3da0016c9e4460e1f5743a3"
EQ_REL = [("P17", "country", "Which country is [X] located in?"), ("P19", "place of birth", "Where was [X] born?"),
          ("P36", "capital", "What is the capital of [X]?"), ("P50", "author", "Who is the author of [X]?"),
          ("P106", "occupation", "What kind of work does [X] do?")]
NB_CURATED_SHA = "f865ba9c31d63e08fe6ca5ec957ee60f4365d0a23bfc9122bfe45fb015ce8291"
NB_CURATED_IDS_SHA = "e41e270c27702ff930365a5b3c8c2f5eaeb206b5485ea6c0deb487d99be00ef0"


def subject_key(t):
    import unicodedata
    t = re.sub(r'\s*\([^()]*\)\s*$', '', t.replace('_', ' ')).casefold()
    return ''.join(c for c in unicodedata.normalize('NFKD', t) if c.isalnum())


def ids_digest(ids):
    import hashlib
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def entityq(pq_questions):
    import zipfile
    from common import A_N_DONORS, norm_answer
    d = os.path.join(DATA, "entityq")
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, "dataset.zip")
    if not os.path.exists(z):
        urllib.request.urlretrieve(EQ_URL, z + ".tmp")
        os.replace(z + ".tmp", z)
    if sha_file(z) != EQ_SHA:
        raise SystemExit("prep: EntityQuestions zip sha256 mismatch")
    path = glob.glob(os.path.join(DATA, "popqa", "**", "test.tsv"), recursive=True)[0]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    blocked = set()
    for r in rows:
        for t in [r["subj"], r["s_wiki_title"]] + json.loads(r["s_aliases"] or "[]"):
            k = subject_key(t)
            if k:
                blocked.add(k)
    out, stats = [], {}
    with zipfile.ZipFile(z) as zf:
        for pid, prop, tmpl in EQ_REL:
            pre, post = tmpl.split("[X]")
            data = json.loads(zf.read(f"dataset/test/{pid}.test.json"))
            cand, bad_t, bad_k = [], 0, 0
            for i, r in enumerate(data):
                q = r["question"]
                if not (q.startswith(pre) and q.endswith(post)) or len(q) <= len(pre) + len(post):
                    bad_t += 1; continue
                subj = q[len(pre):len(q) - len(post)]
                k = subject_key(subj)
                if not k or k in blocked:
                    bad_k += 1; continue
                cand.append((i, q, subj, k, r["answers"]))
            cnt = {}
            for c in cand:
                cnt[c[3]] = cnt.get(c[3], 0) + 1
            dup = sum(1 for c in cand if cnt[c[3]] > 1)
            keep = []
            for i, q, subj, k, ans in cand:
                if cnt[k] > 1:
                    continue
                if not any(norm_answer(a) for a in ans):
                    continue
                keep.append({"qid": f"eq:{pid}:{i}", "question": q, "subj": subj, "subj_key": k, "pid": pid, "prop": prop,
                             "answers": ans, "split": "eq"})
            stats[pid] = {"input": len(data), "template_fail": bad_t, "blocked_or_empty": bad_k, "dup_removed": dup,
                          "retain": len(keep)}
            out += keep
    dig = ids_digest([q["qid"] for q in out])
    if dig != EQ_IDS_SHA or len(out) != 4701:
        raise SystemExit(f"prep: EntityQuestions drift: n={len(out)} ids_sha={dig[:16]}")
    # donors from PopQA development subjects (same mapped prop / different relation), exactly as §2
    dev_first, dev_subj_any = {}, {}
    for q in pq_questions:
        if q["split"] == "dev":
            dev_first.setdefault((q["prop"], q["subj_id"]), q)
            dev_subj_any.setdefault(q["subj_id"], []).append(q)
    by_prop = {}
    for (prop, sid), q in dev_first.items():
        by_prop.setdefault(prop, []).append(q)
    for q in out:
        same = sorted(by_prop[q["prop"]], key=lambda d: h("donor", q["qid"], d["subj_id"]))
        q["donors"] = [d["qid"] for d in same[:A_N_DONORS]]
        other = []
        for sid, lst in dev_subj_any.items():
            c = [d for d in lst if d["prop"] != q["prop"]]
            if c:
                other.append(c[0])
        other.sort(key=lambda d: h("donor", q["qid"], d["subj_id"]))
        q["donors_wrongrel"] = [d["qid"] for d in other[:A_N_DONORS]]
    stats["total"] = len(out); stats["ids_sha"] = dig; stats["distinct_keys"] = len({q["subj_key"] for q in out})
    return out, stats


def nb_curated(wildchat_rows):
    import pandas as pd
    from gate1_rules import norm
    f = glob.glob(os.path.join(DATA, "novelty-bench", "**", "curated-*.parquet"), recursive=True)[0]
    if sha_file(f) != NB_CURATED_SHA:
        raise SystemExit("prep: NB curated parquet sha256 mismatch")
    df = pd.read_parquet(f)
    rows = [{"id": str(r.id), "prompt": str(r.prompt)} for r in df.itertuples()]
    dig = ids_digest([r["id"] for r in rows])
    if len(rows) != 100 or dig != NB_CURATED_IDS_SHA:
        raise SystemExit(f"prep: NB curated drift n={len(rows)} ids_sha={dig[:16]}")
    ov = {norm(r["prompt"]) for r in rows} & {norm(r["prompt"]) for r in wildchat_rows}
    if ov:
        raise SystemExit(f"prep: {len(ov)} curated prompts overlap the queue WildChat set")
    return rows, {"n": len(rows), "ids_sha": dig}


def main(what):
    man_p = os.path.join(OUT, "manifest", "prep.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    if "popqa" in what:
        qs, st = popqa()
        man["popqa"] = {**st, "sha": put("popqa.jsonl", qs)}
    if "protoqa" in what:
        sc, cr = protoqa()
        man["protoqa"] = {"scraped": len(sc), "crowd": len(cr), "sha_scraped": put("protoqa_scraped.jsonl", sc),
                          "sha_crowd": put("protoqa_crowd.jsonl", cr)}
    if "wildchat" in what or "curated" in what:
        wc, st = wildchat()
        man["wildchat"] = {**st, "n": len(wc), "sha": put("wildchat300.jsonl", wc)}
    if "entityq" in what:
        qs = read_jsonl(os.path.join(OUT, "prompts", "popqa.jsonl"))
        eq, st = entityq(qs)
        man["entityq"] = {**st, "sha": put("entityq.jsonl", eq)}  # SEALED confirmation set (§6C)
    if "curated" in what:
        cu, st = nb_curated(wc)
        man["curated"] = {**st, "sha": put("nb_curated.jsonl", cu)}  # SEALED confirmation set (§6C)
    write_json(man_p, man)
    print("prep:", json.dumps(man, indent=None)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:] or ["popqa", "protoqa", "wildchat", "entityq", "curated"])
