"""Exact marginal audit on an enumerated tiny vocabulary: the hashed uniforms are replaced by a midpoint grid, so
each arm's token frequencies must equal its target nucleus probabilities up to grid resolution (1/M per interval
boundary). Antithetic uses k=3 ordered tokens + a tail bin over V=7; arithmetic/DAST first step uses a grid too."""
import os, sys, itertools
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import samplers
from samplers import Antithetic, Arithmetic, nucleus

V, M = 7, 300
z4 = torch.tensor([[2.0, 1.2, 0.9, 0.5, 0.1, -0.3, -2.0], [0.3, 1.5, -0.2, 0.8, 0.0, 1.1, -1.0]])
z2 = z4 + torch.tensor([[0.5, -0.4, 0.3, 0.0, 0.2, -0.1, 0.6], [-0.3, 0.2, 0.1, -0.5, 0.4, 0.0, 0.3]])
grid = [(i + 0.5) / M for i in range(M)]
worst = 0.0
for key in ["logit", "diff", "resid"]:
    cnt = torch.zeros(2, V)
    for ua, ub in itertools.product(grid, grid):
        def fake(*parts):
            return ua if parts[-1] == "anti" else ub
        samplers.hunif = fake
        meta = [{"ns_pair": "p", "ns_row": f"p|arm{a}", "arm": a} for a in (0, 1)]
        ch = Antithetic(meta, key=key, k=3, top_p=1.0)
        t = ch({"logits": {4: z4, 2: z2}, "step": 0, "rows": [0, 1], "live": torch.tensor([True, True])})
        cnt[0, t[0]] += 1; cnt[1, t[1]] += 1
    emp = cnt / (M * M)
    p = nucleus(z4, 1.0, 1.0).float()
    d = (emp - p).abs().max().item(); worst = max(worst, d)
    print(f"anti_{key:5s} max|emp-p| = {d:.5f}")
for perm in [None, torch.tensor([3, 0, 6, 1, 5, 2, 4])]:
    cnt = torch.zeros(2, V)
    for u in grid:
        samplers.code_block = lambda ns, j, u=u: int(u * samplers.ONE)
        meta = [{"ns_pair": "p", "ns_row": f"p|arm{a}", "arm": a} for a in (0, 1)]
        ch = Arithmetic(meta, perm=perm, top_p=1.0)
        t = ch({"logits": {4: z4}, "step": 0, "rows": [0, 1], "live": torch.tensor([True, True])})
        cnt[0, t[0]] += 1; cnt[1, t[1]] += 1
    d = (cnt / M - nucleus(z4, 1.0, 1.0).float()).abs().max().item(); worst = max(worst, d)
    print(f"arith perm={'tour' if perm is not None else 'vocab'} max|emp-p| = {d:.5f}")
tol = 2.0 / M
ok = worst <= tol
print("EXACT OK" if ok else f"EXACT FAIL worst={worst} tol={tol}")

# long horizon: the streaming decoder must not run out of code precision (Astra review §6). Fair binary logits for
# 400 steps on 300 pairs with real hashed code bits: late-step marginals stay ~0.5 for both arms, arms are
# antithetic at step 0, the decoder never breaks its invariant, and the state grows by ~61 bits per step.
import importlib
importlib.reload(samplers)
R, S = 300, 400
meta = [{"ns_pair": f"lh|{i // 2}", "ns_row": f"lh|{i // 2}|arm{i % 2}", "arm": i % 2} for i in range(2 * R)]
ch = samplers.Arithmetic(meta, perm=None, top_p=1.0)
zb = torch.zeros(2 * R, 2)
toks = []
for s in range(S):
    toks.append(ch({"logits": {4: zb}, "step": s, "rows": list(range(2 * R)), "live": torch.ones(2 * R, dtype=torch.bool)}))
T = torch.stack(toks, 1).float()  # [rows, steps]
late = T[:, -50:].mean().item()
late_a, late_b = T[0::2, -50:].mean().item(), T[1::2, -50:].mean().item()
anti0 = (T[0::2, 0] != T[1::2, 0]).float().mean().item()  # fair coin, c and c+1/2 -> always different at step 0
per_step = T[:, -50:].mean(0)
ok_lh = abs(late - 0.5) < 0.03 and abs(late_a - 0.5) < 0.05 and abs(late_b - 0.5) < 0.05 and anti0 == 1.0 \
    and ch.stats["live_repairs"] == 0 and per_step.min().item() > 0.35 and per_step.max().item() < 0.65
print(f"long horizon: late mean {late:.3f} (A {late_a:.3f}, B {late_b:.3f}) step-0 antithetic {anti0:.2f} "
      f"repairs {ch.stats['live_repairs']} state bits {ch.stats['max_state_bits']} -> {'OK' if ok_lh else 'FAIL'}")
sys.exit(0 if ok and ok_lh else 1)
