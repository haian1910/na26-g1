"""Marginal-preservation audit of experiment-B samplers on a small vocabulary (CPU).
For a fixed pair of prefixes (different logits per arm), draw N independent pairs (different stream namespaces)
for one step and compare each arm's empirical token histogram with its target nucleus distribution (TV distance).
Also reports P(arm A == arm B) (coupling should lower it vs iid) and checks the tail bin is exercised."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from samplers import make_b, nucleus

V, N = 96, 6000
g = torch.Generator().manual_seed(0)
z4 = torch.randn(2, V, generator=g) * 0.6          # arm A / arm B prefixes differ
z2 = z4 + torch.randn(2, V, generator=g) * 1.0
perm = torch.randperm(V, generator=g)
p_t = nucleus(z4, 1.0, 0.95)
ok = True
for cell in ["iid", "arith", "dast", "anti_logit", "anti_diff", "anti_resid"]:
    cnt = torch.zeros(2, V)
    same = 0
    in_tail = 0
    for n in range(N):
        meta = [{"ns_pair": f"t|{cell}|{n}", "ns_row": f"t|{cell}|{n}|arm{a}", "arm": a} for a in (0, 1)]
        ch = make_b(cell, meta, tours=perm if cell == "dast" else None)
        ctx = {"logits": {4: z4, 2: z2}, "step": 0, "rows": [0, 1], "live": torch.tensor([True, True])}
        t = ch(ctx)
        cnt[0, t[0]] += 1; cnt[1, t[1]] += 1
        same += int(t[0] == t[1] and False) # different prefixes: equality not meaningful
        top = p_t[0].topk(64).indices
        in_tail += int(t[0] not in top)
    emp = cnt / N
    tv = 0.5 * (emp - p_t).abs().sum(-1)
    # sampling noise scale for TV with N draws over ~K support tokens is about sqrt(K/(2*pi*N))
    K = (p_t > 0).sum(-1).float()
    tol = 3 * torch.sqrt(K / (2 * 3.1416 * N))
    flag = bool((tv < tol).all())
    ok &= flag
    print(f"{cell:11s} TV armA={tv[0]:.4f} armB={tv[1]:.4f} tol~{tol[0]:.4f} tail-bin draws armA={in_tail} {'OK' if flag else 'FAIL'}")
# identical prefixes: coupling effect on collisions
zz = z4[:1].repeat(2, 1); zz2 = z2[:1].repeat(2, 1)
for cell in ["iid", "arith", "dast", "anti_logit", "anti_resid"]:
    same = 0
    for n in range(N):
        meta = [{"ns_pair": f"s|{cell}|{n}", "ns_row": f"s|{cell}|{n}|arm{a}", "arm": a} for a in (0, 1)]
        ch = make_b(cell, meta, tours=perm if cell == "dast" else None)
        t = ch({"logits": {4: zz, 2: zz2}, "step": 0, "rows": [0, 1], "live": torch.tensor([True, True])})
        same += int(t[0] == t[1])
    print(f"same-prefix collision rate {cell:11s} {same / N:.4f}")
print("ALL OK" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
