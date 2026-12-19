"""Token choosers for engine.generate (frozen in notes/advisor_slate_v0.md §§2-3, §6).

Experiment A: Greedy(loop d) and LoopCD (expert = last loop, amateur = loop 1, lambda, alpha plausibility mask).
Experiment B: every chooser below except MixD2D4 / IID(T=1.2) leaves each arm's next-token law equal to the
depth-4 target (T=1, top-p 0.95) given its own prefix; they differ only in how the two arms' uniforms are coupled.
Pairs are rows 2i (arm A) and 2i+1 (arm B). All randomness is hash-derived from per-row/per-pair stream namespaces
(common.hunif), so results do not depend on batch composition. Probabilities and CDFs are float64."""
import math

import torch

from common import hint, hunif

EPS = 1e-12


def nucleus(z, T, top_p):
    """z [B,V] logits -> float64 probs [B,V] restricted to the top-p nucleus (smallest prefix of the sorted
    distribution whose mass reaches top_p, token crossing the threshold included), renormalised."""
    p = torch.softmax(z.double() / T, -1)
    sp, si = p.sort(dim=-1, descending=True, stable=True)  # ties at the cutoff: lower token id first (deterministic)
    cs = sp.cumsum(-1)
    keep_sorted = (cs - sp) < top_p  # mass before this token < top_p
    keep = torch.zeros_like(keep_sorted).scatter(-1, si, keep_sorted)
    p = torch.where(keep, p, torch.zeros_like(p))
    return p / p.sum(-1, keepdim=True)


def inv_cdf(p, u):
    """p [B,V] float64 (any order), u [B] in (0,1) -> index [B] with cdf_{k-1} <= u*total < cdf_k."""
    cdf = p.cumsum(-1)
    x = (u.double() * cdf[:, -1]).clamp(min=0)[:, None]
    k = torch.searchsorted(cdf, x, right=True).squeeze(-1)
    return k.clamp(max=p.shape[-1] - 1)


def U(dev, *parts_per_row):
    return torch.tensor([hunif(*p) for p in parts_per_row], dtype=torch.float64, device=dev)


# ------------------------------------------------------------------ A
class Greedy:
    def __init__(self, loop):
        self.loop = loop

    def __call__(self, ctx):
        return ctx["logits"][self.loop].argmax(-1)


class LoopCD:
    def __init__(self, expert, amateur, lam, alpha):
        self.e, self.a, self.lam, self.alpha = expert, amateur, lam, alpha

    def __call__(self, ctx):
        le = torch.log_softmax(ctx["logits"][self.e], -1)
        la = torch.log_softmax(ctx["logits"][self.a], -1)
        ok = le >= (le.max(-1, keepdim=True).values + math.log(self.alpha))
        s = torch.where(ok, le - self.lam * la, torch.full_like(le, -float("inf")))
        return s.argmax(-1)


# ------------------------------------------------------------------ B
class PairSampler:
    """Base: meta[row] = dict(ns_row=..., ns_pair=..., arm=0|1). Subclasses implement pick()."""
    loops = (4,)

    def __init__(self, meta, T=1.0, top_p=0.95, horizon=32):
        self.meta, self.T, self.top_p, self.H = meta, T, top_p, horizon
        self.stats = {"repairs": 0}

    def target(self, ctx, loop=4, T=None):
        return nucleus(ctx["logits"][loop], self.T if T is None else T, self.top_p)

    def independent(self, p, ctx, purpose="ind"):
        u = U(p.device, *[(self.meta[r]["ns_row"], ctx["step"], purpose) for r in ctx["rows"]])
        return inv_cdf(p, u)


class IID(PairSampler):
    def __call__(self, ctx):
        return self.independent(self.target(ctx), ctx)


class IIDTemp(PairSampler):
    def __call__(self, ctx):
        return self.independent(self.target(ctx, T=1.2), ctx)


class MixD2D4(PairSampler):
    """Arm A from the loop-2 readout, arm B from loop 4, independent (changes arm A's marginal by design)."""
    loops = (2, 4)

    def __call__(self, ctx):
        p2, p4 = self.target(ctx, loop=2), self.target(ctx, loop=4)
        arm = torch.tensor([self.meta[r]["arm"] for r in ctx["rows"]], device=p4.device)
        p = torch.where((arm == 0)[:, None], p2, p4)
        return self.independent(p, ctx)


CODE_BITS = 62
ONE = 1 << CODE_BITS


def code_block(ns_pair, j):
    """Block j (j = 0 most significant) of 62 bits of a pair's code point c in [0,1): an unbounded binary expansion
    generated on demand, so the code never runs out of precision."""
    return hint(ns_pair, "arith_code", j) >> (256 - CODE_BITS)


class Arithmetic(PairSampler):
    """Arithmetic sampling (sequence-level code point, never reset): arm A decodes code c, arm B c + 1/2 mod 1 (the
    top bit flipped). perm: token order of the CDF (None = vocabulary order; DAST = embedding tour), applied after
    top-p. EXACT streaming decoder: token boundaries are B_k = floor(2^62 cdf_k / total) (integers, token k owns
    [B_{k-1}, B_k)); the state is the integer pair (rem, w) with the rescaled code in [rem/w, (rem+1)/w); each step
    appends 62 fresh code bits and picks k with B_{k-1} <= floor((rem 2^62 + bits) / w) < B_k, then
    rem <- rem 2^62 + bits - w B_{k-1}, w <- w (B_k - B_{k-1}). In real arithmetic this is the frozen update
    c <- (c - lo) / p_k; Python integers keep it exact, so each arm samples the distribution defined by these integer
    boundaries exactly at every position (no repairs, no precision exhaustion). Relative to the float64 target the
    boundaries carry the error of the float64 cumulative sum and division (~1e-16 per boundary) plus the 2^-62 floor;
    no universal bound below that is claimed. Zero-width tokens cannot be drawn."""

    def __init__(self, meta, perm=None, **kw):
        super().__init__(meta, **kw)
        self.perm, self._perm_dev = perm, None
        self.state = {}  # global row -> [rem, w, next block]
        self.stats.update(live_repairs=0, max_state_bits=0)

    def __call__(self, ctx):
        p = self.target(ctx)
        dev = p.device
        rows, live = ctx["rows"], ctx["live"].tolist()
        if self.perm is not None:
            if self._perm_dev is None or self._perm_dev.device != p.device:
                self._perm_dev = self.perm.to(dev)
            p = p[:, self._perm_dev]
        cdf = p.cumsum(-1)
        bnd = torch.floor(cdf / cdf[:, -1:] * float(ONE)).to(torch.int64)
        bnd[:, -1] = ONE
        bnd = torch.cummax(bnd, -1).values  # monotone by construction; guard anyway
        pend, q = [], []
        for j, r in enumerate(rows):
            st = self.state.get(r)
            if st is None:
                st = self.state[r] = [0, 1, 0]
            bits = code_block(self.meta[r]["ns_pair"], st[2])
            if st[2] == 0 and self.meta[r]["arm"] == 1:
                bits ^= 1 << (CODE_BITS - 1)  # c + 1/2 mod 1
            x = st[0] * ONE + bits
            pend.append(x)
            q.append(x // st[1])
        qt = torch.tensor(q, dtype=torch.int64, device=dev)
        k = torch.searchsorted(bnd, qt[:, None], right=True).squeeze(-1).clamp(max=p.shape[-1] - 1)
        hi = bnd.gather(-1, k[:, None]).squeeze(-1)
        lo = torch.where(k > 0, bnd.gather(-1, (k - 1).clamp(min=0)[:, None]).squeeze(-1), torch.zeros_like(hi))
        lohi = torch.stack([lo, hi], -1).tolist()
        for j, r in enumerate(rows):
            if not live[j]:
                continue
            lo_j, hi_j = lohi[j]
            st = self.state[r]
            rem, w = pend[j] - st[1] * lo_j, st[1] * (hi_j - lo_j)
            if not (0 <= rem < w):  # impossible in exact arithmetic; counted, never silently repaired
                self.stats["live_repairs"] += 1
                raise RuntimeError(f"arithmetic decoder invariant broken at row {r}")
            st[0], st[1], st[2] = rem, w, st[2] + 1
            self.stats["max_state_bits"] = max(self.stats["max_state_bits"], w.bit_length())
        return self._perm_dev[k] if self.perm is not None else k


class Antithetic(PairSampler):
    """Fresh U per pair and step; arm A takes quantile U, arm B 1-U of its OWN ordered CDF. Order: the top-64
    nucleus tokens by key (ascending, token-id tie-break) plus the rest of the nucleus as one bin with key 0
    (sampled inside proportionally, independent randomness). Keys are centred by the p-weighted mean over the 64,
    so the bin sits at the weighted centre for every key. key in {logit, diff, resid}:
      logit = z4;  diff = z4 - z2;  resid = residual of p-weighted LS of (z4 - z2) on (1, z4).
    Coupled for the first H positions while both arms are live, independent afterwards."""

    def __init__(self, meta, key, k=64, **kw):
        super().__init__(meta, **kw)
        self.key, self.k = key, k
        self.loops = (2, 4) if key in ("diff", "resid") else (4,)

    def keys(self, ctx, p, idx):
        z4 = ctx["logits"][4].double().gather(-1, idx)
        w = p.gather(-1, idx)
        w = w / w.sum(-1, keepdim=True)
        if self.key == "logit":
            y = z4
        else:
            y = z4 - ctx["logits"][2].double().gather(-1, idx)
        if self.key in ("logit", "diff"):
            return y - (w * y).sum(-1, keepdim=True)
        mx, my = (w * z4).sum(-1, keepdim=True), (w * y).sum(-1, keepdim=True)
        vx = (w * (z4 - mx) ** 2).sum(-1, keepdim=True)
        cxy = (w * (z4 - mx) * (y - my)).sum(-1, keepdim=True)
        b = torch.where(vx < 1e-10, torch.zeros_like(vx), cxy / vx.clamp(min=1e-300))
        return (y - my) - b * (z4 - mx)

    def __call__(self, ctx):
        p = self.target(ctx)
        B, V = p.shape
        dev = p.device
        rows, s, live = ctx["rows"], ctx["step"], ctx["live"].tolist()
        out = self.independent(p, ctx)  # default (after horizon / unpaired)
        if s >= self.H:
            return out
        kk = min(self.k, V)
        tv, ti = p.sort(dim=-1, descending=True, stable=True)  # ties: lower token id first (deterministic top-k)
        tv, ti = tv[:, :kk], ti[:, :kk]  # zero-mass entries possible when the nucleus is small: they get zero width
        key = self.keys(ctx, p, ti)
        key = torch.where(tv > 0, key, torch.zeros_like(key))
        tail = (1.0 - tv.sum(-1)).clamp(min=0)
        ids = torch.cat([ti, torch.full((B, 1), V, device=dev, dtype=ti.dtype)], -1)
        keys = torch.cat([key, torch.zeros(B, 1, device=dev, dtype=key.dtype)], -1)
        mass = torch.cat([tv, tail[:, None]], -1)
        o1 = ids.argsort(dim=-1, stable=True)                    # token-id order first ...
        o2 = keys.gather(-1, o1).argsort(dim=-1, stable=True)    # ... then key (stable): ties broken by id
        order = o1.gather(-1, o2)
        ids_o, mass_o = ids.gather(-1, order), mass.gather(-1, order)
        # pair uniforms
        uu_l, cp_l = [0.5] * B, [False] * B
        for j in range(0, B, 2):
            ra, rb = rows[j], rows[j + 1] if j + 1 < B else None
            if rb is None or self.meta[ra]["ns_pair"] != self.meta[rb]["ns_pair"]:
                raise RuntimeError("pairs must occupy adjacent rows")
            if live[j] and live[j + 1]:
                u = hunif(self.meta[ra]["ns_pair"], s, "anti")
                uu_l[j], uu_l[j + 1] = u, 1.0 - u
                cp_l[j] = cp_l[j + 1] = True
        if not any(cp_l):
            return out
        uu = torch.tensor(uu_l, dtype=torch.float64, device=dev)
        coupled = torch.tensor(cp_l, dtype=torch.bool, device=dev)
        e = inv_cdf(mass_o, uu.clamp(EPS, 1 - EPS))
        tok = ids_o.gather(-1, e[:, None]).squeeze(-1)
        in_bin = tok == V
        if in_bin.any():
            pb = p.clone()
            pb.scatter_(-1, ti, 0.0)
            ub = U(dev, *[(self.meta[r]["ns_row"], s, "bin") for r in rows])
            tok = torch.where(in_bin, inv_cdf(pb, ub), tok)
        return torch.where(coupled, tok, out)


def make_b(cell, meta, tours=None, horizon=32, top_p=0.95):
    kw = dict(top_p=top_p, horizon=horizon)
    if cell == "iid":
        return IID(meta, **kw)
    if cell == "iid_t12":
        return IIDTemp(meta, **kw)
    if cell == "mix_d2d4":
        return MixD2D4(meta, **kw)
    if cell == "arith":
        return Arithmetic(meta, perm=None, **kw)
    if cell == "dast":
        return Arithmetic(meta, perm=tours, **kw)
    if cell.startswith("anti_"):
        return Antithetic(meta, key=cell[5:], **kw)
    raise ValueError(cell)
