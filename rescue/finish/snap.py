"""Side experiment: FINISH several SNAPSHOTS of the first attempt.

BP's guess changes from step to step. A decoder can keep the guess of the
first attempt at a few step counts for free (here 40, 55, 70, 85 and 100) and
FINISH each with one residual run. Does that answer more hard shots than
finishing only the final guess, before any flip retry is spent?

    python rescue/finish/snap.py 108 0.003 40000 1000     (first 1000 hard shots)

Writes rescue/finish/out/snap_CODE_pP.pkl. No truth is read here.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
from core import Finisher, lab  # noqa: E402

SNAPS = (40, 55, 70, 85, 100)
_G = {}


def init(code, p):
    _G["F"] = Finisher(code, p)


def job(args):
    gid, s = args
    F = _G["F"]
    F.memo.clear()
    out = dict(gid=gid, snaps={})
    for T in SNAPS:
        F.bpl.max_iter = T
        g, steps, ok = lab.run_bp(F.bpl, s)
        assert not ok
        g = np.asarray(g, dtype=np.uint8).copy()
        ch = F.chain(s, g, 1, 100)
        rec = dict(unsat=int((F.syn(g) ^ s).sum()), ok=ch["ans"] is not None, steps=ch["hist"][0][0])
        if rec["ok"]:
            rec["cls"], rec["cost"] = F.describe(s, ch["ans"])
        out["snaps"][T] = rec
    return out


if __name__ == "__main__":
    code, p, shots, nmax = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    start = time.time()
    seed = int(__import__("os").environ.get("FINISH_SEED", "1"))
    tag = "" if seed == 1 else f"_s{seed}"
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    ids = sorted(int(g) for g in R.hard_ids)[:nmax]          # by shot number: no truth involved
    jobs = [(g, R.syndrome(g, P.m)) for g in ids]
    del R
    with mp.Pool(2, initializer=init, initargs=(code, p)) as pool:
        res = sorted(pool.imap_unordered(job, jobs, chunksize=8), key=lambda r: r["gid"])
    with open(ROOT + f"/rescue/finish/out/snap_{code}_p{p}{tag}.pkl", "wb") as f:
        pickle.dump(res, f, protocol=4)
    print(f"snap {code} p={p}: {len(res)} shots in {time.time() - start:.0f} s", flush=True)
