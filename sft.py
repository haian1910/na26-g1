"""Full fine-tune of the base student on (prompt, answer) pairs; loss on the answer only. Gate-0 recipe, fixed train ids."""
import argparse
import hashlib
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import N_STEPS, plain_prompt, read_jsonl


def load_pairs(records, ids_path):
    """Training records are materialised once by select_train.py; verify the id order against train_ids.json."""
    recs = read_jsonl(records)
    ids = json.load(open(ids_path))
    assert [r["id"] for r in recs] == ids, "training records do not match train_ids.json"
    return [(r["id"], r["prompt"], r["answer"]) for r in recs]


def encode(tok, pairs, max_len):
    data = []
    for _, p, a in pairs:
        pi = tok(plain_prompt(p), add_special_tokens=False)["input_ids"]
        ai = tok(" " + a.strip() + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(pi) > max_len * 3 // 4:
            continue
        data.append(((pi + ai)[:max_len], ([-100] * len(pi) + ai)[:max_len]))
    return data


def batches(data, bs, rng):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [data[j] for j in idx[i:i + bs]]


def collate(b, pad):
    L = max(len(x[0]) for x in b)
    ids = torch.full((len(b), L), pad, dtype=torch.long)
    lab = torch.full((len(b), L), -100, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for i, (x, y) in enumerate(b):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, lab, att


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", required=True, help="exact training records written by select_train.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--micro", type=int, default=16, help="micro-batch; the optimizer batch stays --bs (same math as gate 0)")
    ap.add_argument("--gc", action="store_true", help="gradient checkpointing (only needed on small GPUs)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (off: 56 steps with variable lengths do not amortise compilation)")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--smoke", action="store_true", help="skip the 56-step assertion")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "config.json")):
        print(f"sft: exists, skip {a.out}")
        raise SystemExit
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.student)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pairs = load_pairs(a.records, a.ids)
    ids = [i for i, _, _ in pairs]
    rec_sha = hashlib.sha256(open(a.records, "rb").read()).hexdigest()
    data = encode(tok, pairs, a.max_len)
    steps = a.epochs * math.ceil(len(data) / a.bs)
    print(f"sft: source={a.source} seed={a.seed} examples={len(data)}/{len(ids)} steps={steps} records_sha256={rec_sha[:16]}", flush=True)
    assert len(data) == len(ids), "an id failed to encode (selection should have prevented this)"
    if not a.smoke:
        assert steps == N_STEPS, f"steps {steps} != {N_STEPS}"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # fp32 master weights + bf16 autocast (gate-0 recipe); SDPA dispatches to FlashAttention kernels on Hopper
    model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    if a.gc:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    fwd = torch.compile(model, dynamic=True) if a.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=(dev == "cuda"))
    accum = max(1, a.bs // a.micro)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    rng = random.Random(a.seed)
    step, t0 = 0, time.time()
    model.train()
    for ep in range(a.epochs):
        for big in batches(data, a.bs, rng):
            ntok = sum(sum(1 for t in y if t != -100) for _, y in big)
            tot = 0.0
            for i in range(0, len(big), a.micro):
                x, lab, att = (t.to(dev) for t in collate(big[i:i + a.micro], pad))
                with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    logits = fwd(input_ids=x, attention_mask=att).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)).float(), lab[:, 1:].reshape(-1),
                    ignore_index=-100, reduction="sum") / ntok
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                print(f"sft: step {step}/{steps} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    tmp = a.out.rstrip("/") + ".tmp"  # write then rename, so a periodic sync never uploads a half-written checkpoint
    model.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    os.replace(tmp, a.out)
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
    print(f"sft: done {a.out} examples={len(data)} steps={step} {time.time() - t0:.0f}s peak_mem={mem:.1f}GiB")
