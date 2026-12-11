"""Where my solver and the developer's disagree: is it an exact cost tie?
    python rescue/votesolve/verify/vv_ties.py CODE P SHOTS SEED
No truth is used."""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/rescue/votesolve")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lab, vv_lib, vs_lib
code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
od = os.path.join(HERE, "out", f"{code}_p{p}_n{shots}_s{seed}")
bad = []
for f in glob.glob(os.path.join(od, "A_*.pkl")):
    r = pickle.load(open(f, "rb"))
    if not r["dev_same_answer"]:
        bad.append(int(os.path.basename(f)[2:-4]))
R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
P = lab.Problem(code, p); bp, bpt = P.new_bp(), P.new_bp()
Hd = P.H.toarray().astype(np.uint8); rank = vv_lib.rank_of(Hd); S = vs_lib.Solver(P)
for g in sorted(bad):
    s = R.syndrome(g, P.m)
    out1, _, _ = lab.run_bp(bp, s)
    osc = np.array(bp.oscillation_counts); llr1 = np.array(bp.log_prob_ratios, dtype=np.float64)
    _, sets = lab.trial_sets(P, osc, R.seed_of(g))
    votes = out1.astype(np.int64).copy()
    for pos in sets:
        pos = np.asarray(pos, dtype=np.int64)
        o, _, _ = lab.run_bp(bpt, np.remainder(s + P.syndrome_of(pos), 2))
        o = o.astype(np.int64).copy(); o[pos] = 1 - o[pos]; votes += o
    mine = vv_lib.solve(Hd, s, vv_lib.vote_order(votes, llr1), P.w, rank)["singles"]
    dev = S.solve(s, vs_lib.order_by(votes, llr1), lam1=-1)
    print(f"shot {g}: my cost {P.cost_of(mine):.9f} class {P.cls_of(mine)} | developer's cost {dev['cost']:.9f} class {dev['cls']}"
          f" | cost difference {P.cost_of(mine) - dev['cost']:.2e}")
