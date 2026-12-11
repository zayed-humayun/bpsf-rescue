"""Scout 2: finish a failed attempt instead of throwing it away.

When no BP-SF attempt converges, each failed attempt still ends with a guess
that satisfies almost every check (a median of 3 checks are left unsatisfied
in the best one on the 108-qubit code). Idea: keep the failed guess, and run
BP once more on the small syndrome that is left over ("residual"). If that
converges, guess + residual answer explains the whole syndrome.

    python rescue/scouts/residual_scout.py 108 0.003 40000 1
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
import lab  # noqa: E402

_G = {}


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, bp=P.new_bp(), bpt=P.new_bp(), bpr=P.new_bp())


def finish(P, bpr, s, guess, depth=1):
    """guess: 0/1 vector that does not explain s. Decode what is left.
    Returns (answer indices or None, BP steps used, BP runs used)."""
    steps_used = runs = 0
    g = guess.copy()
    for _ in range(depth):
        r = (s ^ P.syndrome_of(np.flatnonzero(g))).astype(np.uint8)
        out, steps, ok = lab.run_bp(bpr, r)
        steps_used += steps
        runs += 1
        g = g ^ out.astype(np.uint8)
        if ok:
            return np.flatnonzero(g), steps_used, runs
    return None, steps_used, runs


def job(args):
    gid, s, seed, true_cls = args
    P, bp, bpt, bpr = _G["P"], _G["bp"], _G["bpt"], _G["bpr"]
    out1, t1, ok1 = lab.run_bp(bp, s)
    assert not ok1
    osc = np.array(bp.oscillation_counts)
    cands, sets = lab.trial_sets(P, osc, seed)
    guesses = [out1.astype(np.uint8).copy()]
    for pos in sets:
        pos = np.asarray(pos, dtype=np.int64)
        out, steps, ok = lab.run_bp(bpt, np.remainder(s + P.syndrome_of(pos), 2))
        out = out.astype(np.uint8).copy()
        out[pos] = 1 - out[pos]
        guesses.append(out)
    unsat = np.array([int((P.syndrome_of(np.flatnonzero(g)) != s).sum()) for g in guesses])
    res = {}
    cand = []                               # (unsat of the guess, answer cost, class, steps, depth)
    for depth in (1, 3):
        pool = []
        for g, u in zip(guesses, unsat):
            ans, steps, runs = finish(P, bpr, s, g, depth)
            if ans is not None:
                assert np.array_equal(P.syndrome_of(ans), s)
                pool.append((u, P.cost_of(ans), P.cls_of(ans), steps, runs))
        cand.append(pool)
    order = np.argsort(unsat, kind="stable")

    def pick(pool_all, keep):               # finish only the 'keep' best failed attempts
        ok_u = set(unsat[order[:keep]].tolist())
        thr = unsat[order[keep - 1]]
        pool = [c for c in pool_all if c[0] <= thr]
        if not pool:
            return (False, False)
        best = min(pool, key=lambda c: c[1])
        return (True, best[2] == true_cls)

    for depth, pool in zip((1, 3), cand):
        for keep in (1, 5, 20, 101):
            res[f"finish best {keep:>3} failed attempts, {depth} round(s)"] = pick(pool, keep)
    first_only = finish(P, bpr, s, guesses[0], 1)[0]
    res["finish the first attempt only, 1 round"] = (first_only is not None,
                                                     first_only is not None and P.cls_of(first_only) == true_cls)
    steps1 = [c[3] for c in cand[0]]
    info = dict(unsat_min=int(unsat.min()), unsat_med=float(np.median(unsat)),
                finished=len(cand[0]), steps_med=float(np.median(steps1)) if steps1 else np.nan,
                classes=len({c[2] for c in cand[0]}))
    return gid, res, info


if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    start = time.time()
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    noconv = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    jobs = [(g, R.syndrome(g, P.m), R.seed_of(g), int(R.true_cls[g])) for g in noconv]
    with mp.Pool(procs, initializer=init, initargs=(code, p)) as pool:
        out = pool.map(job, jobs, chunksize=2)
    base = int(R.fail_serial.sum())
    mc = base if getattr(R, 'lean', False) else int(R.fail_mincost.sum())   # a lean record has only the repository rule
    print(f"code {code}, p={p}, {shots:,} shots, seed {seed}: BP-SF failures {base} (repository rule), {mc} (rule used on the other shots); "
          f"shots where NO attempt converged: {len(noconv)}")
    print(f"{'how the no-answer shots are handled':<46}{'answered':>9}{'right':>7}{'whole-decoder failures':>25}")
    for nm in out[0][1]:
        ans = sum(r[nm][0] for _, r, _ in out)
        right = sum(r[nm][1] for _, r, _ in out)
        print(f"{nm:<46}{ans:>9}{right:>7}   {mc - right:>10}  ({100 * (mc - right - base) / base:+.0f}% vs BP-SF)")
    info = [i for _, _, i in out]
    print("unsatisfied checks, best failed attempt: median", np.median([i["unsat_min"] for i in info]),
          "| typical failed attempt: median", np.median([i["unsat_med"] for i in info]))
    print("failed attempts (of", len(jobs) and "all)", ") that a single residual run finishes: median",
          np.median([i["finished"] for i in info]), "| steps of a residual run: median",
          np.nanmedian([i["steps_med"] for i in info]), "| distinct classes among finished: median",
          np.median([i["classes"] for i in info]))
    print(f"wall {time.time() - start:.0f} s")
    names = list(out[0][1])
    np.save(ROOT + f"/rescue/scouts/residual_scout_{code}_p{p}" + ("" if seed == 1 else f"_s{seed}") + ".npy",
            np.array([(g, *[int(r[nm][1]) for nm in names]) for g, r, _ in out]))
