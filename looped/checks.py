"""On-device preflight for one Ouro checkpoint (runs before any experiment stage; both GPUs pass before generation).
  python checks.py --model ouro26
0. inputs: the DAST tour of this checkpoint (pinned sha256, integer permutation of 0..V-1).
1. RoPE: inv_freq is FP32 after the BF16 cast; phases at positions up to 8192 within 1e-2 rad of a float64 reference.
2. parity on 8 fixed prefixes: cached incremental decoding vs one uncached forward (per-loop logits), fixed-depth-2
   execution vs the loop-2 readout of a 4-loop forward, left-padded batch vs single rows; decoder-layer calls counted;
   every logit finite; max |diff| and top-1 agreement within explicit tolerances.
3. long prefix (GPU only): ~1k-token BF16 forward vs an FP32 copy of the same weights, per-loop top-1 agreement on the
   last 256 positions (catches precision bugs that CPU FP32 parity cannot see).
4. throughput on real prompts and lengths (A generation, A scoring, B short and B open with the two most expensive
   cells, anti_resid and dast) -> seconds per unit for the queue's projections. Counts and seconds only, no outcomes.
Writes OUT/manifest/checks_<model>.json (+ sidecar); exit 1 if any check fails (a failed custom forward is never a null)."""
import argparse
import json
import math
import os
import time

import torch

from common import (A_SUFFIX, B_COUPLE_H, B_SUFFIX, B_TOP_P, OUT, STOP_IDS, chat_ids, check_tour, finalize, load_tok,
                    model_path, out_ok, read_jsonl, write_json)

TOL = {  # (max |logit diff|, min top-1 agreement) per dtype
    "bf16": {"cached": (2.0, 0.75), "fixed2": (2.0, 0.875), "padded": (2.0, 0.75), "long": (None, 0.80)},
    "fp32": {"cached": (1e-3, 1.0), "fixed2": (1e-3, 1.0), "padded": (1e-3, 1.0), "long": (None, 1.0)},
}


def rope_check(m, dev):
    inv = m.inv_freq
    pos = torch.tensor([0, 1, 384, 768, 2048, 8192], device=dev)
    ph = (pos.float()[:, None] * inv[None]).double()
    hd = m.c["head_dim"]
    ref_inv = 1.0 / (m.c["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float64, device=dev) / hd))
    ref = pos.double()[:, None] * ref_inv[None]
    err = (torch.remainder(ph - ref + math.pi, 2 * math.pi) - math.pi).abs().max().item()
    ok = inv.dtype == torch.float32 and err < 1e-2
    return {"inv_freq_dtype": str(inv.dtype), "max_phase_err_rad": err, "pass": bool(ok)}


def parity(eng, prefixes, tol, log):
    m, dev, dt = eng.m, eng.dev, eng.dtype
    calls = [0]
    hooks = [l.register_forward_hook(lambda *a: calls.__setitem__(0, calls[0] + 1)) for l in m.layers]
    rep = {"prefixes": len(prefixes), "cached_vs_full": [], "fixed2_vs_readout2": [], "padded": [], "layer_calls_ok": True,
           "finite": True}
    fin = lambda x: bool(torch.isfinite(x).all())
    try:
        for x in prefixes:
            t = torch.tensor([x], device=dev)
            n = len(x)
            ok = torch.ones(1, n, dtype=torch.bool, device=dev)
            cache = m.new_cache(1, n, dev, dt)
            calls[0] = 0
            hs, _ = m.step(t, torch.arange(n, device=dev)[None], cache, 0, ok)
            rep["layer_calls_ok"] &= calls[0] == m.n_loops * m.n_layers
            full = m.depth_logits(hs)[0]  # [n, loops, V]
            rep["finite"] &= fin(full)
            k = 4
            cache = m.new_cache(1, n, dev, dt)
            m.step(t[:, :n - k], torch.arange(n - k, device=dev)[None], cache, 0, ok[:, :n - k])
            agree, dmax = [], 0.0
            for j in range(n - k, n):
                hs2, _ = m.step(t[:, j:j + 1], torch.tensor([[j]], device=dev), cache, j, ok[:, :j + 1])
                inc = m.depth_logits(hs2)[0, 0]
                rep["finite"] &= fin(inc)
                dmax = max(dmax, (inc - full[j]).abs().max().item())
                agree += (inc.argmax(-1) == full[j].argmax(-1)).tolist()
            rep["cached_vs_full"].append({"max_abs": dmax, "top1_agree": sum(agree) / len(agree)})
            saved = m.n_loops
            m.n_loops = 2
            try:
                cache = m.new_cache(1, n, dev, dt)
                calls[0] = 0
                hs3, _ = m.step(t, torch.arange(n, device=dev)[None], cache, 0, ok)
                rep["layer_calls_ok"] &= calls[0] == 2 * m.n_layers
            finally:
                m.n_loops = saved
            f2 = m.lm_head(hs3[1][0, -1]).float()
            rep["finite"] &= fin(f2)
            rep["fixed2_vs_readout2"].append({"max_abs": (f2 - full[-1, 1]).abs().max().item(),
                                              "top1_same": bool(f2.argmax() == full[-1, 1].argmax())})
        from ouro_lite import left_pad
        ids, okp, pos = left_pad(prefixes, 0)
        ids, okp, pos = ids.to(dev), okp.to(dev), pos.to(dev)
        cache = m.new_cache(len(prefixes), ids.shape[1], dev, dt)
        hs, _ = m.step(ids, pos, cache, 0, okp)
        lb = m.depth_logits([h[:, -1:] for h in hs])[:, 0]
        rep["finite"] &= fin(lb)
        for i, x in enumerate(prefixes):
            cache = m.new_cache(1, len(x), dev, dt)
            h1, _ = m.step(torch.tensor([x], device=dev), torch.arange(len(x), device=dev)[None], cache, 0,
                           torch.ones(1, len(x), dtype=torch.bool, device=dev))
            l1 = m.depth_logits([h[:, -1:] for h in h1])[0, 0]
            rep["finite"] &= fin(l1)
            rep["padded"].append({"max_abs": (lb[i] - l1).abs().max().item(),
                                  "top1_agree": (lb[i].argmax(-1) == l1.argmax(-1)).float().mean().item()})
    finally:
        for hk in hooks:
            hk.remove()
    d1 = max(r["max_abs"] for r in rep["cached_vs_full"]); a1 = min(r["top1_agree"] for r in rep["cached_vs_full"])
    d2 = max(r["max_abs"] for r in rep["fixed2_vs_readout2"])
    a2 = sum(r["top1_same"] for r in rep["fixed2_vs_readout2"]) / len(prefixes)
    d3 = max(r["max_abs"] for r in rep["padded"]); a3 = min(r["top1_agree"] for r in rep["padded"])
    finite_d = all(math.isfinite(v) for v in (d1, d2, d3))
    rep["pass"] = bool(rep["layer_calls_ok"] and rep["finite"] and finite_d
                       and d1 <= tol["cached"][0] and a1 >= tol["cached"][1]
                       and d2 <= tol["fixed2"][0] and a2 >= tol["fixed2"][1]
                       and d3 <= tol["padded"][0] and a3 >= tol["padded"][1])
    log(f"checks parity: cached max|d|={d1:.3g} top1>={a1:.2f}; fixed2 max|d|={d2:.3g} top1={a2:.2f}; padded "
        f"max|d|={d3:.3g} top1>={a3:.2f}; layer_calls_ok={rep['layer_calls_ok']} finite={rep['finite']} -> "
        f"{'PASS' if rep['pass'] else 'FAIL'}")
    return rep


def long_prefix(eng, model, seq, tol, log):
    """BF16 engine vs an FP32 copy on one long sequence (GPU only)."""
    from ouro_lite import OuroLite
    m, dev = eng.m, eng.dev
    t = torch.tensor([seq], device=dev)
    n = len(seq)
    ok = torch.ones(1, n, dtype=torch.bool, device=dev)
    posn = torch.arange(n, device=dev)[None]
    hs, _ = m.step(t, posn, m.new_cache(1, n, dev, eng.dtype), 0, ok)
    lb = m.depth_logits([h[:, -256:] for h in hs])[0]
    ref = OuroLite.load(model_path(model), dtype=torch.float32, device=dev)
    hr, _ = ref.step(t, posn, ref.new_cache(1, n, dev, torch.float32), 0, ok)
    lr = ref.depth_logits([h[:, -256:] for h in hr])[0]
    del ref, hr
    torch.cuda.empty_cache()
    agree = (lb.argmax(-1) == lr.argmax(-1)).float().mean(0).tolist()  # per loop
    rep = {"tokens": n, "top1_agree_per_loop": agree, "finite": bool(torch.isfinite(lb).all() and torch.isfinite(lr).all()),
           "max_abs_last_loop": (lb[:, -1] - lr[:, -1]).abs().max().item()}
    rep["pass"] = bool(rep["finite"] and min(agree) >= tol["long"][1])
    log(f"checks long prefix ({n} tokens) bf16 vs fp32 top1 per loop {[round(a, 3) for a in agree]} -> "
        f"{'PASS' if rep['pass'] else 'FAIL'}")
    return rep


def throughput(eng, tok, model, log):
    """Seconds per unit on real prompts and lengths; the queue multiplies them by the workload counts."""
    from samplers import Greedy, make_b
    pq = read_jsonl(os.path.join(OUT, "prompts", "popqa.jsonl"))
    wc = read_jsonl(os.path.join(OUT, "prompts", "wildchat300.jsonl"))
    pr = read_jsonl(os.path.join(OUT, "prompts", "protoqa_scraped.jsonl"))
    nl = [i for i in range(len(tok)) if "\n" in tok.decode([i])]
    tours = torch.from_numpy(check_tour(model).astype("int64"))
    res = {}
    sync = torch.cuda.synchronize if eng.dev != "cpu" else (lambda: None)

    def timed(f):
        sync(); t0 = time.time(); out = f(); sync()
        return time.time() - t0, out

    P = [chat_ids(tok, q["question"] + " " + A_SUFFIX) for q in pq[:512]]
    sec, _ = timed(lambda: eng.generate(P, 16, Greedy(4), loops_needed=(4,), stop_ids=STOP_IDS, stop_tokens_extra=nl))
    res["a_gen_d4_per_q"] = sec / len(P)
    items = [(P[i % len(P)], [100 + (i % 50), 200, 300, 400][: 1 + i % 4]) for i in range(2048)]
    sec, _ = timed(lambda: eng.score(items))
    res["a_score_per_item"] = sec / len(items)

    def pairs(n, prompt_of, tag):
        meta, Pb = [], []
        for i in range(n):
            for arm in (0, 1):
                Pb.append(prompt_of(i))
                meta.append({"ns_pair": f"bench|{tag}|{i}", "ns_row": f"bench|{tag}|{i}|arm{arm}", "arm": arm})
        return meta, Pb

    for cell in ("anti_resid", "dast"):
        meta, Pb = pairs(256, lambda i: chat_ids(tok, pr[i % len(pr)]["question"] + " " + B_SUFFIX), "s" + cell)
        ch = make_b(cell, meta, tours=tours, horizon=B_COUPLE_H, top_p=B_TOP_P)
        sec, _ = timed(lambda: eng.generate(Pb, 12, ch, loops_needed=ch.loops, stop_ids=STOP_IDS, stop_tokens_extra=nl, unit=2))
        res[f"b_short_per_pair_{cell}"] = sec / 256
        meta, Po = pairs(48, lambda i: chat_ids(tok, wc[i]["prompt"]), "o" + cell)
        ch = make_b(cell, meta, tours=tours, horizon=B_COUPLE_H, top_p=B_TOP_P)
        sec, _ = timed(lambda: eng.generate(Po, 384, ch, loops_needed=ch.loops, stop_ids=STOP_IDS, unit=2))
        res[f"b_open_per_pair_{cell}"] = sec / 48  # timings only: no per-cell generated lengths are recorded (§6C.2)
    res["b_short_per_pair"] = max(res["b_short_per_pair_anti_resid"], res["b_short_per_pair_dast"])
    res["b_open_per_pair"] = max(res["b_open_per_pair_anti_resid"], res["b_open_per_pair_dast"])
    if eng.dev != "cpu":
        res["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    log("checks throughput: " + json.dumps({k: round(v, 4) for k, v in res.items()}))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-bench", action="store_true")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    path = os.path.join(OUT, "manifest", f"checks_{a.model}.json")
    inputs = [os.path.join(OUT, "prompts", f) for f in ("popqa.jsonl", "wildchat300.jsonl", "protoqa_scraped.jsonl")]
    args = vars(a)
    if out_ok(path, inputs, args) and json.load(open(path)).get("pass"):
        log(f"checks: {a.model} already passed with this code")
        return
    check_tour(a.model)  # raises on a missing, unpinned or malformed tour
    from engine import Engine
    dt = torch.bfloat16 if a.device != "cpu" else torch.float32
    tol = TOL["bf16" if dt == torch.bfloat16 else "fp32"]
    eng = Engine(model_path(a.model), device=a.device, dtype=dt, log=log)
    tok = load_tok(model_path(a.model))
    pq = read_jsonl(inputs[0])
    wc = read_jsonl(inputs[1])
    pre = [chat_ids(tok, q["question"] + " " + A_SUFFIX) for q in pq[:4]] + [chat_ids(tok, w["prompt"])[:256] for w in wc[:4]]
    rep = {"model": a.model, "device": a.device, "dtype": str(dt), "tolerances": tol,
           "sdpa_backends": {"flash": torch.backends.cuda.flash_sdp_enabled(),
                             "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled()} if a.device != "cpu" else None}
    rep["rope"] = rope_check(eng.m, eng.dev)
    log(f"checks rope: {rep['rope']}")
    rep["parity"] = parity(eng, pre, tol, log)
    ok = rep["rope"]["pass"] and rep["parity"]["pass"]
    if a.device != "cpu":
        seq = []
        for w in wc:
            seq += chat_ids(tok, w["prompt"])
            if len(seq) >= 1024:
                break
        rep["long_prefix"] = long_prefix(eng, a.model, seq[:1024], tol, log)
        ok = ok and rep["long_prefix"]["pass"]
    if ok and not a.no_bench:
        rep["throughput"] = throughput(eng, tok, a.model, log)
    rep["pass"] = bool(ok)
    write_json(path, rep)
    finalize(path, inputs, args)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
