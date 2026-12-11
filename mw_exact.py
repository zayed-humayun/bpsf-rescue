"""Exact minimum-cost decoding as a reference point (slow, not a real decoder).

Place this file in the root of the BP-SF repository, next to lab.py.

For one syndrome it finds the cheapest set of faults that explains it, by
integer programming (HiGHS through scipy). It uses no knowledge of the true
error. Costs get a tiny random perturbation so that exact ties between
logical classes are broken at random rather than by solver habit.

    python mw_exact.py --code 72 --p 0.002 --shots 300000 --sample 8000

runs it on every shot where BP-SF (lowest-cost rule) failed and on a random
sample of shots where BP-SF was right, and estimates what an exact
minimum-cost decoder would score on the whole batch.
"""
import argparse
import multiprocessing as mp
import time

import numpy as np
import scipy.sparse as sp

import lab

_G = {}


def setup(code, p):
    P = lab.Problem(code, p)
    A = sp.hstack([P.H.astype(float), -2 * sp.identity(P.m)]).tocsr()
    maxz = np.asarray(P.H.sum(axis=1)).ravel() // 2
    _G.update(P=P, A=A, maxz=maxz)
    return P


def solve(syndrome, upper=None, seed=0, time_limit=120):
    """Cheapest answer for this syndrome. Returns (fault indices, proven optimal)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    P, A, maxz = _G["P"], _G["A"], _G["maxz"]
    w = P.w * (1 + 1e-7 * np.random.default_rng(seed).random(P.n))
    c = np.concatenate([w, np.zeros(P.m)])
    s = syndrome.astype(float)
    cons = [LinearConstraint(A, s, s)]
    if upper is not None:                      # a known answer bounds the search
        cons.append(LinearConstraint(c.reshape(1, -1), -np.inf, upper * (1 + 1e-6) + 1e-6))
    res = milp(c, constraints=cons, integrality=np.ones(P.n + P.m),
               bounds=Bounds(np.zeros(P.n + P.m), np.concatenate([np.ones(P.n), maxz])),
               options=dict(time_limit=time_limit, mip_rel_gap=0.0))
    if res.x is None:
        return None, False
    return np.flatnonzero(res.x[:P.n] > 0.5).astype(np.int32), res.status == 0


def _job(args):
    gid, syndrome, upper = args
    idx, proven = solve(syndrome, upper, seed=gid)
    P = _G["P"]
    if idx is None:
        return gid, -1, np.inf, False
    return gid, P.cls_of(idx), P.cost_of(idx), proven


def best_known_cost(R, gid):
    """Cost of BP-SF's cheapest answer for the shot (None if it has none)."""
    if R.ok1[gid]:
        return float(R.cost1[gid])
    conv = [t["cost"] for t in R.hard[gid]["trials"] if t["ok"]]
    return min(conv) if conv else None


def run(code, p, shots, seed, ids, procs=4):
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    jobs = [(int(g), R.syndrome(g, P.m), best_known_cost(R, g)) for g in ids]
    with mp.Pool(procs, initializer=setup, initargs=(code, p)) as pool:
        out = pool.map(_job, jobs, chunksize=8)
    return R, {g: (c, cost, ok) for g, c, cost, ok in out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", default="72")
    ap.add_argument("--p", type=float, default=0.002)
    ap.add_argument("--shots", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sample", type=int, default=8000,
                    help="random shots where BP-SF was right, to see what exact decoding breaks")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    start = time.time()
    R = lab.records(a.code, a.p, shots=a.shots, seed=a.seed)
    d = lab.CODES[a.code]["d"]
    fails = np.flatnonzero(R.fail_mincost)
    right = np.flatnonzero(~R.fail_mincost)
    samp = np.random.default_rng(0).choice(right, min(a.sample, len(right)), replace=False)
    R, res = run(a.code, a.p, a.shots, a.seed, np.concatenate([fails, samp]))
    true = R.true_cls
    fixed = sum(res[g][0] == true[g] for g in fails)
    broke = sum(res[g][0] != true[g] for g in samp)
    unproven = sum(not res[g][2] for g in res)
    est = (len(fails) - fixed) + broke * len(right) / len(samp)
    print(f"code {a.code}, p={a.p}, {a.shots:,} shots  (wall {time.time() - start:.0f} s, {unproven} not proven optimal)")
    print(f"BP-SF failures: repository rule {int(R.fail_serial.sum())}, lowest-cost rule {len(fails)}")
    print(f"exact minimum-cost decoding gets {fixed} of those {len(fails)} right ({100 * fixed / len(fails):.0f}%)")
    print(f"and gets {broke} wrong out of {len(samp)} sampled shots that BP-SF had right")
    print(f"estimated failures of exact minimum-cost decoding on all shots: {est:.0f} "
          f"(BP-SF repository rule {int(R.fail_serial.sum())}; ratio {est / R.fail_serial.sum():.2f})")
    print(f"per-round logical error: exact min-cost {lab.per_round(est, a.shots, d):.3e}, "
          f"BP-SF {lab.per_round(R.fail_serial.sum(), a.shots, d):.3e}")
    if a.out:
        ids = np.array(sorted(res))
        np.savez_compressed(a.out, ids=ids, cls=np.array([res[g][0] for g in ids]),
                            cost=np.array([res[g][1] for g in ids]),
                            proven=np.array([res[g][2] for g in ids]))
