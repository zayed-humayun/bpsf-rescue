"""Control for early finishing: simply let the FIRST ATTEMPT run longer.

For every hard shot the first BP attempt is rerun with a step limit of 400
(BP is deterministic, so this is the same run continued). The step at which
it converges, if it does, tells what a limit of 200, 300 or 400 would give.

    python rescue/finish/patience_first.py 108 0.003 40000

Writes rescue/finish/out/pf_CODE_pP.pkl. No truth is read here.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import pickle
import sys
import time

sys.path.insert(0, ROOT + "/rescue/finish")
from core import Finisher, lab  # noqa: E402

_G = {}


def init(code, p, limit):
    _G["F"] = Finisher(code, p)
    _G["limit"] = limit


def job(args):
    gid, s = args
    F = _G["F"]
    ok, steps, ans = F.long_run(s, None, _G["limit"])
    if not ok:
        return dict(gid=gid, ok=False, steps=steps, limit=_G["limit"])
    assert steps > 100
    cls, cost = F.describe(s, ans)
    return dict(gid=gid, ok=True, steps=steps, cls=cls, cost=cost, limit=_G["limit"])


if __name__ == "__main__":
    code, p, shots = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 400      # step limit of the long run
    start = time.time()
    seed = int(__import__("os").environ.get("FINISH_SEED", "1"))
    tag = "" if seed == 1 else f"_s{seed}"
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    jobs = [(int(g), R.syndrome(int(g), P.m)) for g in R.hard_ids]
    del R
    with mp.Pool(2, initializer=init, initargs=(code, p, limit)) as pool:
        res = sorted(pool.imap_unordered(job, jobs, chunksize=8), key=lambda r: r["gid"])
    with open(ROOT + f"/rescue/finish/out/pf_{code}_p{p}{tag}.pkl", "wb") as f:
        pickle.dump(res, f, protocol=4)
    print(f"pf {code} p={p}: done {len(res)} shots in {time.time() - start:.0f} s", flush=True)
