"""Primary gate-1 statistics from judge outputs (PLAN.md decision rule). Usage: python analyze.py <OUT dir> [--json out.json]"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict
from math import comb

ARMS = ["granite33_8b", "human"]


def rj(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def arm_ideas(rec):
    """distinct judge groups that contain >= 1 of each arm's answers"""
    if not rec["valid"]:
        return None
    lab = {}
    for gi, g in enumerate(rec["groups"]):
        for i in g:
            lab[i - 1] = gi
    out = {a: set() for a in ARMS}
    for pos, (arm, _) in enumerate(rec["order"]):
        out[arm].add(lab[pos])
    return {a: len(out[a]) for a in ARMS}


def ari(a, b):
    n = len(a)
    if n < 2:
        return 1.0
    cont = defaultdict(int)
    for x, y in zip(a, b):
        cont[(x, y)] += 1
    ra, rb = defaultdict(int), defaultdict(int)
    for (x, y), v in cont.items():
        ra[x] += v; rb[y] += v
    s = sum(comb(v, 2) for v in cont.values())
    sa, sb, tot = sum(comb(v, 2) for v in ra.values()), sum(comb(v, 2) for v in rb.values()), comb(n, 2)
    exp = sa * sb / tot
    mx = (sa + sb) / 2
    return 1.0 if mx == exp else (s - exp) / (mx - exp)


def boot(vals, B=10000, seed=0):
    rng = random.Random(seed); n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return ms


def q(ms, p):
    return ms[min(len(ms) - 1, max(0, int(round(p * (len(ms) - 1)))))]


def compute(out, limit=0, n_draws=8, seeds=(0, 1, 2), unparsed_frac=0.02, invalid_frac=0.05):
    """Decision rule of PLAN.md with strict completeness checks. Precedence (frozen 2026-12-15, before results):
    integrity/failure-limit violation -> INCONCLUSIVE; else ADVANCE; else INVESTIGATE QUALITY; else DROP (95% CI of D
    entirely inside (-0.30, +0.30)); else INCONCLUSIVE. Every outcome is PROVISIONAL until human validation."""
    jd = os.path.join(out, "judge")
    ev = [r["id"] for r in rj(os.path.join(out, "prompts", "eval.jsonl"))]
    problems = []
    if limit:  # smoke tests only
        ev = ev[:limit]
    elif len(ev) != 300 or len(set(ev)) != 300:
        problems.append(f"eval prompt file has {len(ev)} rows / {len(set(ev))} unique ids, expected exactly 300")
    ev = list(dict.fromkeys(ev))
    # ---- pass 1: every (arm, seed, prompt, draw) labelled exactly once
    lab, dup = {}, 0
    for arm in ARMS:
        for sd in seeds:
            f = os.path.join(jd, f"p1_S_qwen3_1p7b__{arm}__s{sd}.jsonl")
            if not os.path.exists(f):
                problems.append(f"missing pass-1 file {os.path.basename(f)}"); continue
            for r in rj(f):
                key = (arm, sd, r["id"], r["k"])
                dup += key in lab
                lab[key] = r["usable"]
    expected = [(a, sd, i, k) for a in ARMS for sd in seeds for i in ev for k in range(n_draws)]
    missing1 = sum(k not in lab for k in expected)
    unparsed = sum(lab.get(k) is None for k in expected)  # includes missing
    extra = len(set(lab) - set(expected))
    # exact key sets are integrity checks, separate from the judge-failure tolerance below
    if dup or extra or missing1:
        problems.append(f"pass-1 key mismatch: duplicates {dup}, unexpected {extra}, missing {missing1}")
    null = sum(lab[k] is None for k in expected if k in lab)
    if null > unparsed_frac * len(expected):
        problems.append(f"unparsed pass-1 labels {null} > {unparsed_frac:.0%} of {len(expected)}")
    usable = lambda a, sd, i: [k for k in range(n_draws) if lab.get((a, sd, i, k)) is True]
    # ---- pass 2: one forward grouping per (prompt, seed); membership must equal the pass-1 positives
    fw, mism, dup2, wrongseed = {}, 0, 0, 0
    for sd in seeds:
        f = os.path.join(jd, f"p2_s{sd}.jsonl")
        if not os.path.exists(f):
            problems.append(f"missing pass-2 file {os.path.basename(f)}"); continue
        for r in rj(f):
            if r["seed"] != sd:
                wrongseed += 1; continue
            if (r["id"], sd) in fw:
                dup2 += 1; continue
            if r["valid"]:
                got = sorted((a, k) for a, k in r["order"])
                want = sorted((a, k) for a in ARMS for k in usable(a, r["seed"], r["id"]))
                if got != want:
                    mism += 1; r = dict(r, valid=False)
            fw[(r["id"], r["seed"])] = r
    tasks = [(i, sd) for i in ev for sd in seeds]
    miss2, extra2 = len(set(tasks) - set(fw)), len(set(fw) - set(tasks))
    if dup2 or wrongseed or miss2 or extra2:
        problems.append(f"pass-2 key mismatch: duplicates {dup2}, wrong seed {wrongseed}, missing {miss2}, unexpected {extra2}")
    if mism:
        problems.append(f"{mism} groupings do not match pass-1 positives")
    invalid = sum(not fw[t]["valid"] for t in tasks if t in fw)  # judge failures among present rows
    if invalid > invalid_frac * len(tasks):
        problems.append(f"invalid pass-2 groupings {invalid} > {invalid_frac:.0%} of {len(tasks)}")
    # ---- statistics
    ok_ids = [i for i in ev if all((fw.get((i, sd)) or {}).get("valid") for sd in seeds)]
    ideas = {(i, sd): arm_ideas(fw[(i, sd)]) for i in ok_ids for sd in seeds}
    D = [sum(ideas[(i, sd)][ARMS[0]] - ideas[(i, sd)][ARMS[1]] for sd in seeds) / len(seeds) for i in ok_ids]
    rate = lambda a, sd, i: len(usable(a, sd, i)) / n_draws
    U_all = [sum(rate(ARMS[0], sd, i) - rate(ARMS[1], sd, i) for sd in seeds) / len(seeds) for i in ev]
    U_sub = [sum(rate(ARMS[0], sd, i) - rate(ARMS[1], sd, i) for sd in seeds) / len(seeds) for i in ok_ids]
    res = {"n_eval_prompts": len(ev), "n_prompts_in_D": len(ok_ids), "seeds": list(seeds),
           "pass1_expected": len(expected), "pass1_missing": missing1, "pass1_unparsed_or_missing": unparsed,
           "pass2_expected": len(tasks), "pass2_invalid": invalid, "pass2_missing": miss2, "pass1_null": null, "pass2_membership_mismatch": mism,
           "usable_rate": {f"{a}_s{sd}": sum(rate(a, sd, i) for i in ev) / max(1, len(ev)) for a in ARMS for sd in seeds},
           "problems": problems}
    if U_all:
        bu = boot(U_all, seed=1)
        res.update({"usability_diff_mean_all": sum(U_all) / len(U_all), "usability_diff_lb95_onesided_all": q(bu, 0.05)})
    if U_sub:
        res["usability_diff_mean_D_subset"] = sum(U_sub) / len(U_sub)
    if D:
        bd = boot(D)
        res.update({"D_mean": sum(D) / len(D), "D_ci95": [q(bd, 0.025), q(bd, 0.975)],
                    "ideas_mean": {a: sum(ideas[(i, sd)][a] for i in ok_ids for sd in seeds) / (len(ok_ids) * len(seeds)) for a in ARMS},
                    "D_per_seed": {sd: sum(ideas[(i, sd)][ARMS[0]] - ideas[(i, sd)][ARMS[1]] for i in ok_ids) / len(ok_ids) for sd in seeds}})
    if problems or not D or not U_all:
        dec = "INCONCLUSIVE (data integrity / judge failure limits: see problems)"
    else:
        lo, hi = res["D_ci95"]
        ulb = res["usability_diff_lb95_onesided_all"]
        if hi < -0.30 and ulb > -0.03:
            dec = "ADVANCE"
        elif hi < -0.30:
            dec = "INVESTIGATE QUALITY (effect present but usability drops)"
        elif lo > -0.30 and hi < 0.30:
            dec = "DROP H2 as M1 motivation (95% CI inside +-0.30)"
        else:
            dec = "INCONCLUSIVE (expand before more GPU time)"
    res["decision_rule_outcome"] = dec + " - PROVISIONAL until human validation"
    # ---- reversed-order check (reported, not part of the decision)
    aris, dd = [], []
    for sd in seeds:
        f = os.path.join(jd, f"p2rev_s{sd}.jsonl")
        for r in (rj(f) if os.path.exists(f) else []):
            a = fw.get((r["id"], r["seed"]))
            if not a or not a["valid"] or not r["valid"]:
                continue
            la = {tuple(a["order"][i - 1]): gi for gi, g in enumerate(a["groups"]) for i in g}
            lb = {tuple(r["order"][i - 1]): gi for gi, g in enumerate(r["groups"]) for i in g}
            keys = sorted(la)
            aris.append(ari([la[k] for k in keys], [lb[k] for k in keys]))
            ca, cb = arm_ideas(a), arm_ideas(r)
            dd.append((cb[ARMS[0]] - cb[ARMS[1]]) - (ca[ARMS[0]] - ca[ARMS[1]]))
    if aris:
        res["order_check"] = {"n": len(aris), "mean_ARI": sum(aris) / len(aris), "mean_change_in_D": sum(dd) / len(dd)}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--json", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests only: first N eval prompts")
    a = ap.parse_args()
    r = compute(a.out, a.limit)
    print(json.dumps(r, indent=1))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
