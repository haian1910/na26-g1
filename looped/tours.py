"""DAST vocabulary tours, precomputed OFFLINE by the owner and shipped as pinned files (tours/<model>.npy).
Frozen in notes/advisor_slate_v0.md §3 "DAST implementation note":
  all raw input-embedding rows (FP32, no normalisation), Euclidean distance; nearest-neighbour tour from ID 0
  (smaller ID breaks ties; 64-NN lists, exhaustive unvisited search when a list is exhausted); cyclic 2-opt, at most
  20 sweeps, anchors ascending, for edge (a,b) try c in a's neighbour list (distance order) with d = succ(c),
  skip overlapping edges, first strict reduction wins, reverse b..c, advance anchor; stop after a sweep without
  improvement. Rotate to start at 0 with its smaller adjacent ID second.
usage: python tours.py <model_dir> <out.npy>   (writes <out>.json with sha256, lengths, sweeps, time)"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch


def embeddings(model_dir):
    from safetensors import safe_open
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, f), "pt") as g:
                for k in g.keys():
                    if k.endswith("embed_tokens.weight"):
                        return g.get_tensor(k).float().numpy()
    raise SystemExit("no embed_tokens.weight")


def knn(E, k=64, block=2048):
    X = torch.from_numpy(E).double()
    sq = (X * X).sum(1)
    n = X.shape[0]
    nbr = np.empty((n, k), dtype=np.int64)
    for s in range(0, n, block):
        d2 = sq[s:s + block, None] + sq[None] - 2 * X[s:s + block] @ X.T
        d2[torch.arange(d2.shape[0]), torch.arange(s, s + d2.shape[0])] = float("inf")
        # distance order, smaller ID breaks ties: sort by (d2, id) via stable sort on ids then d2
        v, i = torch.topk(d2, k + 8, largest=False)  # small slack for ties at the boundary
        v, i = v.numpy(), i.numpy()
        for r in range(v.shape[0]):
            o = np.lexsort((i[r], v[r]))[:k]
            if v[r][o[-1]] >= v[r].max():  # the k-th distance ties the slack's end: tied smaller IDs may lie outside
                row = d2[r].numpy()
                nbr[s + r] = np.lexsort((np.arange(n), row))[:k]
                KNN_FULL_ROWS.append(s + r)
            else:
                nbr[s + r] = i[r][o]
    return nbr


KNN_FULL_ROWS = []  # rows that needed the exhaustive (distance, id) sort


def _dist(E, a, b):
    d = E[a] - E[b]
    return float(np.sqrt(np.dot(d, d)))


def nn_tour(E, nbr):
    """Nearest-neighbour tour. Exhaustive fallback, exact and fast: one float64 matrix-vector pass gives
    d2 ~ |u|^2 - 2 u.c + |c|^2 for every node; unvisited nodes within a margin of the minimum (2e-9 relative, far
    above float64 error for 2048-dim dots) are re-scored with the reference formula einsum((u-c)^2) and the smallest
    (distance, id) wins. Identical choices to scoring every unvisited node with the reference formula."""
    n = E.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=np.int64)
    cur, fallbacks = 0, 0
    Ed = E.astype(np.float64)
    sq = np.einsum("ij,ij->i", Ed, Ed)
    tol_base = 1e-9 * (sq.max() * 2) + 1e-12
    for t in range(n):
        tour[t] = cur
        visited[cur] = True
        if t % 5000 == 0:
            print(f"  nn_tour step {t}/{n} fallbacks {fallbacks}", flush=True)
        if t == n - 1:
            break
        nxt = -1
        for c in nbr[cur]:
            if not visited[c]:
                nxt = int(c)
                break
        if nxt < 0:
            fallbacks += 1
            approx = sq - 2.0 * (Ed @ Ed[cur]) + sq[cur]
            approx[visited] = np.inf
            m = approx.min()
            cand = np.flatnonzero(approx <= m + 2 * tol_base)
            d = Ed[cand] - Ed[cur]
            d2 = np.einsum("ij,ij->i", d, d)
            nxt = int(cand[np.lexsort((cand, d2))[0]])
        cur = nxt
    return tour, fallbacks


def tour_len(E, tour):
    d = E[tour] - E[np.roll(tour, -1)]
    return float(np.sqrt(np.einsum("ij,ij->i", d, d)).sum())


def two_opt(E, tour, nbr, max_sweeps=20):
    n = len(tour)
    memo = {}

    def dist(E, a, b):  # exact memo: the reference distance is bitwise symmetric (negating d leaves d.d unchanged)
        k = (a, b) if a < b else (b, a)
        v = memo.get(k)
        if v is None:
            v = memo[k] = _dist(E, a, b)
        return v
    pos = np.empty(n, dtype=np.int64)
    pos[tour] = np.arange(n)
    sweeps, moves = 0, 0
    for sweep in range(max_sweeps):
        improved = False
        sweeps += 1
        for a in range(n):
            b = int(tour[(pos[a] + 1) % n])
            dab = dist(E, a, b)
            for c in nbr[a]:
                c = int(c)
                d = int(tour[(pos[c] + 1) % n])
                if c == b or d == a or c == a:
                    continue
                delta = dist(E, a, c) + dist(E, b, d) - dab - dist(E, c, d)
                if delta < 0:
                    i, j = (pos[a] + 1) % n, pos[c]  # reverse tour[i..j] cyclically (b .. c)
                    if i <= j:
                        seg = tour[i:j + 1][::-1].copy()
                        tour[i:j + 1] = seg
                        pos[seg] = np.arange(i, j + 1)
                    else:  # wraps: reverse the complement d .. a instead (same cycle, opposite orientation)
                        i2, j2 = (j + 1) % n, (i - 1) % n
                        seg = tour[i2:j2 + 1][::-1].copy()
                        tour[i2:j2 + 1] = seg
                        pos[seg] = np.arange(i2, j2 + 1)
                    moves += 1
                    improved = True
                    break  # first strict reduction wins; advance anchor
        print(f"  2-opt sweep {sweeps} moves so far {moves}", flush=True)
        if not improved:
            break
    return tour, sweeps, moves


def canonical(tour):
    n = len(tour)
    k = int(np.flatnonzero(tour == 0)[0])
    t = np.roll(tour, -k)
    if t[1] > t[-1]:
        t = np.concatenate([[0], t[1:][::-1]])
    return t


def main(model_dir, out):
    t0 = time.time()
    E = embeddings(model_dir)
    nbr = knn(E)
    t1 = time.time()
    tour, fb = nn_tour(E, nbr)
    L0 = tour_len(E, tour)
    t2 = time.time()
    tour, sweeps, moves = two_opt(E, tour.copy(), nbr)
    tour = canonical(tour)
    L1 = tour_len(E, tour)
    assert sorted(tour.tolist()) == list(range(E.shape[0])), "not a bijection"
    np.save(out, tour.astype(np.int32))
    meta = {"model_dir": model_dir, "n": int(E.shape[0]), "sha256_ids": hashlib.sha256(tour.astype("<i4").tobytes()).hexdigest(),
            "len_nn": L0, "len_final": L1, "knn_full_sort_rows": len(KNN_FULL_ROWS), "nn_fallbacks": fb, "sweeps": sweeps, "moves": moves,
            "sec_knn": round(t1 - t0, 1), "sec_nn": round(t2 - t1, 1), "sec_2opt": round(time.time() - t2, 1)}
    json.dump(meta, open(out[:-4] + ".json", "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
