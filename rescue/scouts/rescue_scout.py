"""Scout: when EVERY BP-SF attempt fails, can the failed attempts be combined?

On the 108-qubit code almost all of BP-SF's failures are shots where neither
the first attempt nor any of the 100 retries converged, so BP-SF has no answer.
Each failed attempt still ends with a guess. This script lets the failed
attempts vote on which faults happened, orders the faults by votes and solves
the check equations in that order (the same kind of solve BP-OSD does with a
single BP run's beliefs). Controls: the same solve ordered by the first
attempt's beliefs alone (plain OSD-0), and a second wave of ordinary retries.

    python rescue/scouts/rescue_scout.py 108 0.003 40000 1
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


def solve_in_order(Hd, s, order):
    """Explain syndrome s using the first independent columns in 'order'.
    Returns fault indices (or None if s cannot be explained)."""
    A = np.concatenate([Hd[:, order], s[:, None]], axis=1).astype(np.uint8)
    m, n = A.shape[0], A.shape[1] - 1
    rank, piv = 0, []
    for c in range(n):
        if rank == m:
            break
        rows = np.flatnonzero(A[rank:, c])
        if len(rows) == 0:
            continue
        r = rows[0] + rank
        if r != rank:
            A[[rank, r]] = A[[r, rank]]
        others = np.flatnonzero(A[:, c])
        others = others[others != rank]
        A[others] ^= A[rank]
        piv.append(c)
        rank += 1
    if A[rank:, n].any():
        return None
    return np.array([order[c] for i, c in enumerate(piv) if A[i, n]], dtype=np.int64)


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, Hd=P.H.toarray().astype(np.uint8), bp=P.new_bp(), bpt=P.new_bp())


def job(args):
    gid, s, seed, true_cls = args
    P, Hd, bp, bpt = _G["P"], _G["Hd"], _G["bp"], _G["bpt"]
    out1, t1, ok1 = lab.run_bp(bp, s)
    assert not ok1
    llr1 = np.array(bp.log_prob_ratios)
    osc = np.array(bp.oscillation_counts)
    cands, sets = lab.trial_sets(P, osc, seed)
    votes = out1.astype(np.int32).copy()
    llr_sum = llr1.copy()
    votes20 = None
    unsat = [int((P.syndrome_of(np.flatnonzero(out1)) != s).sum())]
    for k, pos in enumerate(sets):
        pos = np.asarray(pos, dtype=np.int64)
        out, steps, ok = lab.run_bp(bpt, np.remainder(s + P.syndrome_of(pos), 2))
        assert not ok
        out = out.copy()
        out[pos] = 1 - out[pos]
        votes += out
        l = np.array(bpt.log_prob_ratios)
        l[pos] = -np.abs(l[pos])            # the retry assumed these faults happened
        llr_sum += l
        unsat.append(int((P.syndrome_of(np.flatnonzero(out)) != s).sum()))
        if k == 19:
            votes20 = votes.copy()
    res = {}
    orders = {
        "first attempt beliefs (plain OSD-0)": np.argsort(llr1, kind="stable"),
        "votes of all failed attempts": np.lexsort((llr1, -votes)),
        "votes of first 20 retries": np.lexsort((llr1, -votes20)),
        "summed beliefs of all attempts": np.argsort(llr_sum, kind="stable"),
        "votes then summed beliefs": np.lexsort((llr_sum, -votes)),
    }
    for name, order in orders.items():
        sol = solve_in_order(Hd, s, order)
        ok = sol is not None and np.array_equal(P.syndrome_of(sol), s)
        res[name] = (bool(ok and P.cls_of(sol) == true_cls), P.cost_of(sol) if ok else np.inf)
    # control: a second wave of ordinary BP-SF retries (fresh random flip sets)
    _, sets2 = lab.trial_sets(P, osc, seed + 7919)
    best = None
    for pos in sets2:
        ok, steps, idx = lab.run_retry(P, bpt, s, pos)
        if ok and (best is None or P.cost_of(idx) < best[0]):
            best = (P.cost_of(idx), P.cls_of(idx))
    res["second wave of retries (control)"] = (bool(best is not None and best[1] == true_cls),
                                               best[0] if best else np.inf)
    info = dict(n_voted=int((votes > 0).sum()), unsat_min=min(unsat), unsat_med=float(np.median(unsat)),
                second_wave_answered=best is not None)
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
    names = list(out[0][1])
    base = int(R.fail_serial.sum())
    print(f"code {code}, p={p}, {shots:,} shots: BP-SF failures {base} (repository rule), "
          f"{int(R.fail_mincost.sum())} (lowest-cost rule); shots where NO attempt converged: {len(noconv)}")
    print(f"{'how the no-answer shots are handled':<40}{'right':>7}{'of':>5}{'':>3}{'whole-decoder failures':>24}")
    for nm in names:
        right = sum(r[nm][0] for _, r, _ in out)
        print(f"{nm:<40}{right:>7}{len(noconv):>5}   {int(R.fail_mincost.sum()) - right:>10}  "
              f"({100 * (int(R.fail_mincost.sum()) - right - base) / base:+.0f}% vs BP-SF)")
    info = [i for _, _, i in out]
    print("faults with at least one vote: median", np.median([i["n_voted"] for i in info]),
          "| unsatisfied checks in the best failed attempt: median", np.median([i["unsat_min"] for i in info]),
          "| second wave gave an answer in", sum(i["second_wave_answered"] for i in info), "shots")
    print(f"wall {time.time() - start:.0f} s")
    np.save(ROOT + f"/rescue/scouts/rescue_scout_{code}_p{p}.npy",
            np.array([(g, *[r[nm][0] for nm in names]) for g, r, _ in out]))
