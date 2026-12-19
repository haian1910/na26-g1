"""Standalone Ouro (ByteDance looped LM) forward pass with a per-loop KV cache and per-depth readouts.

Written from modeling_ouro.py (HF rev 574fa66 / 1ed0425, md5 5a0c3755...) so that it does not depend on the
transformers version: sandwich-norm decoder layer, default RoPE, final norm after every loop (and fed into the
next loop), exit gate per loop, separate KV per (loop, layer). tests/test_ouro_lite.py checks logits against the
official code on fixed prefixes.

Why a re-implementation: the decoding rules under study need, at every generated token, the next-token
distribution of EVERY loop on the same prefix plus the exit-gate pdf. All loops are always computed, so the KV
cache of every loop is complete (no early-exit KV gaps); only the readout changes.
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, nh, nkv, hd, ff = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["intermediate_size"]
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.q_proj = nn.Linear(h, nh * hd, bias=False)
        self.k_proj = nn.Linear(h, nkv * hd, bias=False)
        self.v_proj = nn.Linear(h, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, h, bias=False)
        self.gate_proj = nn.Linear(h, ff, bias=False)
        self.up_proj = nn.Linear(h, ff, bias=False)
        self.down_proj = nn.Linear(ff, h, bias=False)
        e = c["rms_norm_eps"]
        self.input_layernorm, self.input_layernorm_2 = RMSNorm(h, e), RMSNorm(h, e)
        self.post_attention_layernorm, self.post_attention_layernorm_2 = RMSNorm(h, e), RMSNorm(h, e)

    def forward(self, x, cos, sin, kv, start, mask):
        """x [B,T,H]; kv = (K,V) preallocated [B,nkv,L,hd]; tokens go to slots start..start+T; mask [B,1,T,start+T] bool."""
        B, T, _ = x.shape
        r = x
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        K, V = kv
        K[:, :, start:start + T] = k
        V[:, :, start:start + T] = v
        Kc, Vc = K[:, :, :start + T], V[:, :, :start + T]
        if self.nkv != self.nh:
            Kc = Kc.repeat_interleave(self.nh // self.nkv, dim=1)
            Vc = Vc.repeat_interleave(self.nh // self.nkv, dim=1)
        a = F.scaled_dot_product_attention(q, Kc, Vc, attn_mask=mask)
        a = self.o_proj(a.transpose(1, 2).reshape(B, T, -1))
        x = r + self.input_layernorm_2(a)
        r = x
        h = self.post_attention_layernorm(x)
        h = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return r + self.post_attention_layernorm_2(h)


def rope(x, cos, sin):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class OuroLite(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.n_layers = c["num_hidden_layers"]
        self.n_loops = int(c.get("total_ut_steps", 4))
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Layer(c) for _ in range(self.n_layers)])
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.early_exit_gate = nn.Linear(c["hidden_size"], 1)
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        hd = c["head_dim"]
        self.register_buffer("inv_freq", 1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2).float() / hd)), persistent=False)

    @classmethod
    def load(cls, path, dtype=torch.bfloat16, device="cpu", n_loops=None):
        from safetensors.torch import load_file
        c = json.load(open(os.path.join(path, "config.json")))
        if n_loops is not None:
            c["total_ut_steps"] = n_loops
        with torch.device("meta"):
            m = cls(c)
        sd = {}
        for f in sorted(os.listdir(path)):
            if f.endswith(".safetensors"):
                sd.update(load_file(os.path.join(path, f)))
        out = {}
        for k, v in sd.items():
            k2 = k[len("model."):] if k.startswith("model.") else k
            k2 = k2.replace("self_attn.", "").replace("mlp.", "")
            out[k2] = v
        m = m.to_empty(device=device)
        missing, unexpected = m.load_state_dict(out, strict=False)
        missing = [k for k in missing if k != "inv_freq"]
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
        m = m.to(dtype).eval()
        # RoPE frequencies stay FP32 AFTER the dtype cast (a BF16 buffer gives phase errors of ~0.4 rad at position 384
        # for theta 1e6, head_dim 128); same FP32 formula as the HF default rotary embedding.
        hd = c["head_dim"]
        m.inv_freq = (1.0 / (c["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))).to(device)
        return m

    def new_cache(self, B, max_len, device, dtype):
        c = self.c
        shape = (B, c["num_key_value_heads"], max_len, c["head_dim"])
        return [[(torch.empty(shape, device=device, dtype=dtype), torch.empty(shape, device=device, dtype=dtype))
                 for _ in range(self.n_layers)] for _ in range(self.n_loops)]

    def _cos_sin(self, pos, dtype):
        f = pos.float()[..., None] * self.inv_freq  # [B,T,hd/2]
        e = torch.cat((f, f), dim=-1)
        return e.cos().to(dtype)[:, None], e.sin().to(dtype)[:, None]

    @torch.no_grad()
    def step(self, ids, pos, cache, start, key_ok):
        """One forward over T new tokens. ids/pos [B,T]; key_ok [B, start+T] bool (False = padding slot).
        Returns hidden states after every loop (list of [B,T,H], already normed) and exit-gate logits [B,T,n_loops]."""
        B, T = ids.shape
        x = self.embed_tokens(ids)
        cos, sin = self._cos_sin(pos, x.dtype)
        L = start + T
        causal = torch.ones(T, L, dtype=torch.bool, device=ids.device).tril(diagonal=start)
        mask = causal[None, None] & key_ok[:, None, None, :L]
        # a fully masked query row (left padding) would give NaN; let it see itself (its output is never used)
        eye = torch.zeros(T, L, dtype=torch.bool, device=ids.device)
        eye[torch.arange(T), start + torch.arange(T)] = True
        mask = mask | (eye[None, None] & ~mask.any(-1, keepdim=True))
        hs, gates = [], []
        for u in range(self.n_loops):
            for li, layer in enumerate(self.layers):
                x = layer(x, cos, sin, cache[u][li], start, mask)
            x = self.norm(x)
            hs.append(x)
            gates.append(self.early_exit_gate(x).squeeze(-1))
        return hs, torch.stack(gates, -1)

    def depth_logits(self, hs):
        """[B,T,n_loops,V] float32 logits of every loop's readout."""
        return torch.stack([self.lm_head(h).float() for h in hs], dim=2)


def exit_pdf(gate_logits):
    """Ouro exit distribution: p_k = lambda_k * prod_{j<k}(1-lambda_j), last loop takes the remainder."""
    lam = torch.sigmoid(gate_logits.float())
    n = lam.shape[-1]
    rem = torch.ones_like(lam[..., 0])
    ps = []
    for k in range(n):
        if k < n - 1:
            ps.append(lam[..., k] * rem)
            rem = rem * (1 - lam[..., k])
        else:
            ps.append(rem)
    return torch.stack(ps, -1)


def left_pad(batch_ids, pad_id):
    """List of token lists -> ids [B,T] left padded, key_ok [B,T], pos [B,T] (0 at first real token)."""
    T = max(len(x) for x in batch_ids)
    B = len(batch_ids)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    ok = torch.zeros((B, T), dtype=torch.bool)
    for i, x in enumerate(batch_ids):
        ids[i, T - len(x):] = torch.tensor(x, dtype=torch.long)
        ok[i, T - len(x):] = True
    pos = (ok.long().cumsum(-1) - 1).clamp(min=0)
    return ids, ok, pos
