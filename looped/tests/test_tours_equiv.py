"""Bit-identical equivalence of tours.py against tests/tours_reference.py on real-embedding subsets.
usage: python test_tours_equiv.py <model_dir>"""
import os, sys, time, importlib.util
import numpy as np
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
HERE = os.path.dirname(os.path.abspath(__file__))
ref = load("tref", os.path.join(HERE, "tours_reference.py"))
new = load("tnew", os.path.join(HERE, "..", "tours.py"))
E_all = ref.embeddings(sys.argv[1])
ok = True
for seed, n in [(0, 3000), (1, 6000)]:
    ids = np.sort(np.random.default_rng(seed).choice(E_all.shape[0], n, replace=False))
    E = np.ascontiguousarray(E_all[ids])
    nbr = ref.knn(E)
    assert (nbr == new.knn(E)).all()
    t0 = time.time(); tr, fr = ref.nn_tour(E, nbr); t1 = time.time(); tn, fn = new.nn_tour(E, nbr); t2 = time.time()
    same_nn = np.array_equal(tr, tn) and fr == fn
    a = time.time(); r2 = ref.two_opt(E, tr.copy(), nbr); b = time.time(); n2 = new.two_opt(E, tn.copy(), nbr); c = time.time()
    same_2 = np.array_equal(r2[0], n2[0]) and r2[1:] == n2[1:]
    print(f"n={n} fallbacks={fr} nn equal={same_nn} ({t1-t0:.1f}s vs {t2-t1:.1f}s); 2-opt equal={same_2} sweeps/moves {r2[1:]} ({b-a:.1f}s vs {c-b:.1f}s)", flush=True)
    ok &= same_nn and same_2
print("EQUIV OK" if ok else "EQUIV FAIL"); sys.exit(0 if ok else 1)
