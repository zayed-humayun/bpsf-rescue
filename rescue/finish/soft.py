"""Side experiment: FINISH with a 'soft' guess.

Plain FINISH decodes the leftover syndrome with the ORIGINAL fault
probabilities, so undoing a fault of the guess looks as unlikely as adding a
new fault. Here the faults that are in the current guess get probability Q of
being undone (Q = 0.5 means 'no opinion'). Only the K best failed guesses
(fewest unsatisfied checks) are finished, up to 3 rounds, step limit 100.

    python rescue/finish/soft.py 108 0.003 40000

Writes rescue/finish/out/soft_CODE_pP.pkl. No truth is read here.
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

QS = (None, 0.5, 0.1)       # None = plain FINISH (control, must match the main data)
K, ROUNDS, LIMIT = 20, 3, 100
_G = {}


def init(code, p):
    _G["F"] = Finisher(code, p)


def soft_chain(F, s, guess, q):
    P = F.P
    g = guess.copy()
    hist = []
    F.bpr.max_iter = LIMIT
    for _ in range(ROUNDS):
        r = s ^ F.syn(g)
        pri = P.priors.copy()
        if q is not None:
            pri[g == 1] = q
        F.bpr.update_channel_probs(pri)
        out, steps, ok = lab.run_bp(F.bpr, r)
        hist.append(int(steps))
        g ^= np.asarray(out, dtype=np.uint8)
        if ok:
            ans = np.flatnonzero(g).astype(np.int32)
            cls, cost = F.describe(s, ans)
            return dict(ok=True, hist=hist, cls=cls, cost=cost)
    return dict(ok=False, hist=hist)


def job(args):
    gid, s, seed = args
    F = _G["F"]
    g0, t1, ok1, osc = F.first_attempt(s)
    _, sets = lab.trial_sets(F.P, osc, seed)
    guesses = [g0] + [F.retry(s, pos)[0] for pos in sets]
    unsat = np.array([int((F.syn(g) ^ s).sum()) for g in guesses])
    best = np.argsort(unsat, kind="stable")[:K]
    out = dict(gid=gid, best=best, chains={})
    for q in QS:
        out["chains"][q] = [soft_chain(F, s, guesses[j], q) for j in best]
    F.bpr.update_channel_probs(F.P.priors)
    return out


if __name__ == "__main__":
    code, p, shots = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    start = time.time()
    seed = int(__import__("os").environ.get("FINISH_SEED", "1"))
    tag = "" if seed == 1 else f"_s{seed}"
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    noans = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    jobs = [(g, R.syndrome(g, P.m), R.seed_of(g)) for g in noans]
    del R
    with mp.Pool(2, initializer=init, initargs=(code, p)) as pool:
        res = sorted(pool.imap_unordered(job, jobs), key=lambda r: r["gid"])
    with open(ROOT + f"/rescue/finish/out/soft_{code}_p{p}{tag}.pkl", "wb") as f:
        pickle.dump(res, f, protocol=4)
    print(f"soft {code} p={p}: {len(res)} shots in {time.time() - start:.0f} s", flush=True)
