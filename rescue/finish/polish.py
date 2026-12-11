"""Side experiment: POLISH a finished answer.

A finished answer is 'failed guess + corrections' and tends to carry extra
faults, so it costs more than it should and is sometimes in the wrong class.
Polish: run ordinary BP on the ORIGINAL syndrome once more, but with the
probability of every fault of the finished answer raised to Q (a hint, not a
constraint). If BP converges, its output is a new valid answer; the decoder
then takes the lowest-cost answer among finished and polished ones.

    python rescue/finish/polish.py 108 0.003 40000

Reads out/main_CODE_pP.pkl (finished answers of the no-answer shots), writes
out/polish_CODE_pP.pkl. No truth is read here. Single process.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
from core import Finisher, lab  # noqa: E402

QS = (0.05, 0.2)
CAP = 12                    # polish at most this many distinct answers per shot (lowest cost first)

if __name__ == "__main__":
    code, p, shots = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    seed = int(os.environ.get("FINISH_SEED", "1"))
    tag = "" if seed == 1 else f"_s{seed}"
    start = time.time()
    R = lab.records(code, p, shots=shots, seed=seed)
    F = Finisher(code, p)
    P = F.P
    with open(ROOT + f"/rescue/finish/out/main_{code}_p{p}{tag}.pkl", "rb") as f:
        main = pickle.load(f)
    res = []
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else None      # optional: only the first few shots (a test)
    if nmax:
        main, tag = main[:nmax], tag + f".first{nmax}"
    for shot in main:
        s = R.syndrome(shot["gid"], P.m)
        distinct = {}
        for L, chains in shot["chains"].items():
            for c in chains:
                if c is not None and c["ok"]:
                    distinct.setdefault(c["sol"].tobytes(), (float(c["cost"]), int(c["cls"]), c["sol"], L, len(c["hist"])))
        cand = sorted(distinct.values(), key=lambda a: a[0])[:CAP]
        rows = []
        for cost, cls, sol, L, rounds in cand:
            for q in QS:
                pri = P.priors.copy()
                pri[sol] = np.maximum(pri[sol], q)
                F.bpl.update_channel_probs(pri)
                F.bpl.max_iter = 100
                out, steps, ok = lab.run_bp(F.bpl, s)
                row = dict(src_cost=cost, src_cls=cls, src_L=L, src_rounds=rounds, q=q, ok=bool(ok), steps=int(steps))
                if ok:
                    idx = np.flatnonzero(out).astype(np.int32)
                    row["cls"], row["cost"] = F.describe(s, idx)       # cost with the original fault costs
                rows.append(row)
        res.append(dict(gid=shot["gid"], n_distinct=len(distinct), rows=rows))
    F.bpl.update_channel_probs(P.priors)
    with open(ROOT + f"/rescue/finish/out/polish_{code}_p{p}{tag}.pkl", "wb") as f:
        pickle.dump(res, f, protocol=4)
    print(f"polish {code} p={p}: done {len(res)} shots in {time.time() - start:.0f} s", flush=True)
