"""Quick check of the verifier's solver against the developer's cached seed-1
guesses: same votes -> does my solver give the developer's reported classes?
(Development set only; no fresh shots here.)

    python rescue/votesolve/verify/vv_check_s1.py 108 0.003 40000 1 [limit]
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/votesolve")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402
import vv_lib  # noqa: E402

code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
P = lab.Problem(code, p)
Hd = P.H.toarray().astype(np.uint8)
rank = vv_lib.rank_of(Hd)
cdir = os.path.join(ROOT + "/rescue/votesolve/cache", f"{code}_p{p}_n{shots}_s{seed}")
with open(ROOT + f"/rescue/votesolve/decoders_{code}_p{p}_n{shots}_s{seed}.pkl", "rb") as f:
    dev = pickle.load(f)
ids = sorted(dev)[:limit]
same_plain = same_single = same_osd = 0
ts = []
for g in ids:
    sh = vs_lib.load_shot(cdir, g)
    s, G, llr1 = sh["s"], sh["G"], sh["llr1"]
    votes = G.sum(axis=0).astype(np.int64)
    t0 = time.time()
    r = vv_lib.solve(Hd, s, vv_lib.vote_order(votes, llr1), P.w, rank)
    ts.append(time.time() - t0)
    for k in ("plain", "singles"):
        assert np.array_equal(P.syndrome_of(r[k]), s)
    o = vv_lib.solve(Hd, s, np.argsort(llr1, kind="stable"), P.w, rank)
    same_plain += P.cls_of(r["plain"]) == dev[g]["vote-ordered solve, plain"]["ans"]["cls"]
    d = dev[g]["vote-ordered solve + all singles"]["ans"]
    same_single += (P.cls_of(r["singles"]) == d["cls"]) and abs(P.cost_of(r["singles"]) - d["cost"]) < 1e-6
    d = dev[g]["control: OSD + all singles, first attempt's beliefs"]["ans"]
    same_osd += (P.cls_of(o["singles"]) == d["cls"]) and abs(P.cost_of(o["singles"]) - d["cost"]) < 1e-6
print(f"{code} p={p} seed {seed}: rank {rank}; {len(ids)} shots; my solver vs developer's stored answers: "
      f"plain same class {same_plain}, +singles same class and cost {same_single}, OSD+singles same {same_osd}; "
      f"my solve {1000 * np.median(ts):.0f} ms median")
