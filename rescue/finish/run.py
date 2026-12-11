"""Heavy lifting for the FINISH lane. Writes per-shot data; never reads the truth.

    python rescue/finish/run.py KIND CODE P SHOTS [MAXSHOTS]

KIND
  main   no-answer shots: redo the first attempt and every flip retry, then
         FINISH each of the failed guesses with several (step limit, rounds)
  ctrl   no-answer shots: controls. PATIENCE (the same runs with 400 steps)
         and a second and a third wave of ordinary flip retries
  early  every hard shot: FINISH the first attempt only
  lean   hard shots listed in out/lean_ids_CODE_pP.npy: FINISH the first
         attempt and the failed ones among the first NLEAN retries

Output: rescue/finish/out/KIND_CODE_pP.pkl  (a list of per-shot dicts)
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
from core import Finisher, lab, pack_chain  # noqa: E402

OUT = ROOT + "/rescue/finish/out"
SEED = int(os.environ.get("FINISH_SEED", "1"))      # record-set seed (default: the development sets)
TAG = "" if SEED == 1 else f"_s{SEED}"
WAVE_SEED = 7919          # wave w (2, 3) uses the shot's seed + 7919 * (w - 1)
NLEAN = 10
_G = {}


def chain_plan(code, kind):
    """(step limit, max rounds) of the FINISH chains. Largest limit first,
    so that shorter limits can reuse runs that converged early."""
    if kind == "early":
        if code == "72":
            return ((100, 1),)               # the small code: only the schedule that is reported
        return ((100, 3), (50, 3), (20, 5))
    if code == "72":
        return ((100, 3), (20, 5))
    return ((100, 3), (20, 10))      # limit 50 is left out here to save time


def init(code, p):
    _G["F"] = Finisher(code, p)
    _G["code"] = code


def job_main(args):
    """Redo BP-SF's runs for one shot and FINISH the failed guesses.
    which = None: all runs; else the indices to treat (0 = first attempt,
    k = k-th retry in BP-SF's order)."""
    gid, s, seed, which = args
    F = _G["F"]
    P = F.P
    F.memo.clear()
    t0 = time.time()
    g0, t1, ok1, osc = F.first_attempt(s)
    assert not ok1
    _, sets = lab.trial_sets(P, osc, seed)
    ids = list(range(len(sets) + 1)) if which is None else list(which)
    guesses, gok, gsteps = [], [], []
    for k in ids:
        if k == 0:
            g, steps, ok = g0, t1, False
        else:
            g, steps, ok = F.retry(s, sets[k - 1])
        guesses.append(g)
        gok.append(ok)
        gsteps.append(steps)
    unsat = np.array([int((F.syn(g) ^ s).sum()) for g in guesses], dtype=np.int32)
    out = dict(gid=gid, ids=np.array(ids), ok=np.array(gok), steps=np.array(gsteps),
               unsat=unsat, gweight=np.array([int(g.sum()) for g in guesses]), chains={})
    for limit, rmax in chain_plan(_G["code"], "main"):
        out["chains"][limit] = [None if ok else pack_chain(F, s, F.chain(s, g, rmax, limit))
                                for g, ok in zip(guesses, gok)]
    out["wall"] = time.time() - t0
    return out


def job_ctrl(args):
    gid, s, seed, _ = args
    F = _G["F"]
    P = F.P
    t0 = time.time()
    g0, t1, ok1, osc = F.first_attempt(s)
    assert not ok1
    _, sets = lab.trial_sets(P, osc, seed)
    patience = []
    for pos in [None] + sets:
        ok, steps, ans = F.long_run(s, pos, 400)
        if ok:
            assert steps > 100
            cls, cost = F.describe(s, ans)
            patience.append((True, steps, cls, cost))
        else:
            patience.append((False, steps, -1, np.inf))
    waves = {}
    for w in (2, 3):
        _, sets_w = lab.trial_sets(P, osc, seed + WAVE_SEED * (w - 1))
        res = []
        for pos in sets_w:
            ok, steps, idx = lab.run_retry(P, F.bpt, s, pos)
            if ok:
                cls, cost = F.describe(s, idx)
                res.append((True, steps, cls, cost))
            else:
                res.append((False, steps, -1, np.inf))
        waves[w] = res
    return dict(gid=gid, patience=patience, waves=waves, wall=time.time() - t0)


def job_early(args):
    gid, s, seed, _ = args
    F = _G["F"]
    F.memo.clear()
    g0, t1, ok1, osc = F.first_attempt(s)
    assert not ok1
    out = dict(gid=gid, unsat=int((F.syn(g0) ^ s).sum()), gweight=int(g0.sum()), chains={})
    for limit, rmax in chain_plan(_G["code"], "early"):
        out["chains"][limit] = pack_chain(F, s, F.chain(s, g0, rmax, limit))
    return out


if __name__ == "__main__":
    kind, code, p, shots = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    maxshots = int(sys.argv[5]) if len(sys.argv) > 5 else None
    os.makedirs(OUT, exist_ok=True)
    start = time.time()
    R = lab.records(code, p, shots=shots, seed=SEED)
    P = lab.Problem(code, p)
    hard = [int(g) for g in R.hard_ids]
    noans = [g for g in hard if not any(t["ok"] for t in R.hard[g]["trials"])]
    which = None
    if kind in ("main", "ctrl"):
        ids, fn = noans, (job_main if kind == "main" else job_ctrl)
    elif kind == "early":
        ids, fn = hard, job_early
    elif kind == "lean":
        ids = [int(g) for g in np.load(f"{OUT}/lean_ids_{code}_p{p}{TAG}.npy")]
        fn, which = job_main, list(range(NLEAN + 1))
    else:
        raise SystemExit("unknown kind")
    offset = int(sys.argv[6]) if len(sys.argv) > 6 else 0     # optional: a slice of the shot list
    if maxshots:
        ids = ids[offset:offset + maxshots]
    jobs = [(g, R.syndrome(g, P.m), R.seed_of(g), which) for g in ids]
    del R
    path = f"{OUT}/{kind}_{code}_p{p}{TAG}.pkl" + (f".from{offset}n{maxshots}" if maxshots else "")
    res = []
    with mp.Pool(2, initializer=init, initargs=(code, p)) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1 if kind != "early" else 8)):
            res.append(r)
            if (k + 1) % 20 == 0 and kind != "early":
                with open(path + ".tmp", "wb") as f:
                    pickle.dump(sorted(res, key=lambda r: r["gid"]), f, protocol=4)
                os.replace(path + ".tmp", path + ".part")
                print(f"{kind} {code} p={p}: {k + 1}/{len(jobs)} shots, {time.time() - start:.0f} s", flush=True)
    res.sort(key=lambda r: r["gid"])
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f, protocol=4)
    os.replace(path + ".tmp", path)
    if os.path.exists(path + ".part"):
        os.remove(path + ".part")
    print(f"{kind} {code} p={p}: done {len(res)} shots in {time.time() - start:.0f} s -> {path}", flush=True)
