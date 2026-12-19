"""Compare ouro_lite against the official modeling_ouro.py (needs a transformers version that runs the remote code,
e.g. 4.55). usage: python check_ouro_ref.py <model_dir> [dtype=float32]
Reference outputs are computed first and the official model is freed before ouro_lite is loaded (one copy in RAM).
Checks: (1) per-loop logits and exit pdf on full prefixes; (2) cached incremental decoding == full forward;
(3) left-padded batch == unpadded rows; (4) cached greedy continuation == official uncached greedy (depth 4)."""
import gc, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ouro_lite import OuroLite, exit_pdf, left_pad


def ref_pdf(gate_logits):
    """Independent exit pdf from the official gate logits: p_k = l_k prod_{j<k}(1-l_j), last loop takes the rest."""
    lam = torch.sigmoid(gate_logits.float())
    out, surv = [], torch.ones_like(lam[..., 0])
    for k in range(lam.shape[-1]):
        pk = surv if k == lam.shape[-1] - 1 else lam[..., k] * surv
        out.append(pk)
        surv = surv * (1 - lam[..., k])
    return torch.stack(out, -1)


path = sys.argv[1]; dt = getattr(torch, sys.argv[2] if len(sys.argv) > 2 else "float32")
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(path)
texts = ["The capital of France is", "Write a haiku about autumn leaves falling on a quiet pond at dusk."]
ids = [tok(t)["input_ids"] for t in texts]
R = {}
with torch.no_grad():
    ref = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=dt, attn_implementation="eager").eval()
    for i, x in enumerate(ids):
        _, hs_ref, g_ref = ref.model(input_ids=torch.tensor([x]), use_cache=False)
        R[("logits", i)] = torch.stack([ref.lm_head(h).float() for h in hs_ref], 2)
        R[("pdf", i)] = ref_pdf(torch.cat(g_ref, -1))
    seq = list(ids[0]); R["gen"] = []  # official greedy at depth 4 without its cache class (its Cache API varies by version)
    for _ in range(8):
        nt = ref(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].argmax().item(); R["gen"].append(nt); seq.append(nt)
    del ref; gc.collect()

    lite = OuroLite.load(path, dtype=dt)
    worst, worst_pdf, top1_all = 0.0, 0.0, True
    for i, x in enumerate(ids):
        t = torch.tensor([x]); lref = R[("logits", i)]
        cache = lite.new_cache(1, len(x), "cpu", dt)
        hs, g = lite.step(t, torch.arange(len(x))[None], cache, 0, torch.ones(1, len(x), dtype=torch.bool))
        l = lite.depth_logits(hs)
        d = (l - lref).abs().max().item(); worst = max(worst, d)
        gd = (exit_pdf(g) - R[("pdf", i)]).abs().max().item(); worst_pdf = max(worst_pdf, gd)
        top1_all &= bool((l.argmax(-1) == lref.argmax(-1)).all())
        print(f"full len={len(x)} max|dlogit|={d:.2e} max|dpdf|={gd:.2e} top1-agree per loop",
              [(l[0, -1, k].argmax() == lref[0, -1, k].argmax()).item() for k in range(l.shape[2])],
              "pdf(last pos)", [round(v, 3) for v in R[("pdf", i)][0, -1].tolist()])
        n = len(x) - 3
        cache = lite.new_cache(1, len(x), "cpu", dt); ok = torch.ones(1, len(x), dtype=torch.bool)
        lite.step(t[:, :n], torch.arange(n)[None], cache, 0, ok[:, :n])
        for j in range(n, len(x)):
            hs, _ = lite.step(t[:, j:j + 1], torch.tensor([[j]]), cache, j, ok[:, :j + 1])
            d = (lite.depth_logits(hs)[0, 0] - lref[0, j]).abs().max().item(); worst = max(worst, d)
        print(f"  incremental (3 cached steps) last max|dlogit|={d:.2e}")
    pid, ok, pos = left_pad(ids, 0)
    cache = lite.new_cache(2, pid.shape[1], "cpu", dt)
    hs, _ = lite.step(pid, pos, cache, 0, ok)
    lb = lite.depth_logits(hs)
    for i, x in enumerate(ids):
        d = (lb[i, -1] - R[("logits", i)][0, -1]).abs().max().item(); worst = max(worst, d)
        print(f"padded row {i} last-pos max|dlogit|={d:.2e}")
    seq = list(ids[0]); cache = lite.new_cache(1, len(seq) + 8, "cpu", dt); ok = torch.ones(1, len(seq) + 8, dtype=torch.bool)
    hs, _ = lite.step(torch.tensor([seq]), torch.arange(len(seq))[None], cache, 0, ok[:, :len(seq)]); out = []
    for j in range(8):
        nt = lite.depth_logits(hs)[0, -1, -1].argmax().item(); out.append(nt)
        p = len(seq); seq.append(nt)
        hs, _ = lite.step(torch.tensor([[nt]]), torch.tensor([[p]]), cache, p, ok[:, :p + 1])
    print("official greedy:", R["gen"], "\nlite greedy    :", out, "match", R["gen"] == out)
tol = 1e-3 if dt == torch.float32 else 0.5
ok = worst <= tol and worst_pdf <= 1e-4 and (top1_all or dt != torch.float32) and R["gen"] == out
print("WORST", worst, "WORST_PDF", worst_pdf, "TOP1_ALL", top1_all, "->", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
