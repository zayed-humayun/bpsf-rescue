"""Ceiling attempt: exact minimum-cost answers for no-answer shots by integer
programming (mw_exact.py, HiGHS through scipy), with a time limit per shot.

    python rescue/reference/milp_try.py CODE FIRST N TIME_LIMIT [upper]

Solves the no-answer shots number FIRST .. FIRST+N-1 (in shot order).
With 'upper', the cost of the BP1000+OSD-10 answer (from bposd.py's output; a
decoder output, not the truth) is given to the solver as an upper bound.
The truth is used only to score the returned answers.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/reference")
import lab  # noqa: E402
import mw_exact  # noqa: E402
import refcfg  # noqa: E402



def main():
    code, first, n, tl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    use_upper = len(sys.argv) > 5 and sys.argv[5] == "upper"
    p, shots, seed, OUT = refcfg.cfg(code)
    P = mw_exact.setup(code, p)
    R = lab.records(code, p, shots=shots, seed=seed)
    noans = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    ids = noans[first:first + n]
    upper = {}
    if use_upper:
        for part in (0, 1):
            z = np.load(f"{OUT}/bposd_{code}_i1000_all_{part}of2.npz")
            upper.update(zip(z["ids"].tolist(), z["cost_w"].tolist()))
    rows = []
    for g in ids:
        s = R.syndrome(g, P.m)
        t = time.time()
        idx, proven = mw_exact.solve(s, upper=upper.get(g), seed=g, time_limit=tl)
        el = time.time() - t
        if idx is None:
            rows.append((g, el, False, False, -1, np.inf))
            print(f"shot {g}: no answer found in {el:.0f} s", flush=True)
            continue
        assert np.array_equal(P.syndrome_of(idx), s)
        cls, cost = P.cls_of(idx), P.cost_of(idx)
        right = cls == R.true_cls[g]          # scoring only
        rows.append((g, el, True, bool(proven), cls, cost))
        print(f"shot {g}: {el:6.1f} s  proven optimal {bool(proven)}  cost {cost:.2f} "
              f"(true error's cost {R.true_cost[g]:.2f})  right class {bool(right)}", flush=True)
    tag = f"milp_{code}_{first}_{n}_t{int(tl)}" + ("_upper" if use_upper else "")
    a = np.array(rows, dtype=float)
    np.savez(f"{OUT}/{tag}.npz", ids=a[:, 0].astype(int), wall=a[:, 1], found=a[:, 2].astype(bool),
             proven=a[:, 3].astype(bool), cls=a[:, 4].astype(int), cost=a[:, 5])
    tr = R.true_cls[a[:, 0].astype(int)]
    pr = a[:, 3].astype(bool)
    print(f"{tag}: {len(rows)} shots | answer found {int(a[:, 2].sum())} | proven optimal {int(pr.sum())} | "
          f"proven and right class {int((pr & (a[:, 4] == tr)).sum())} | "
          f"any answer in right class {int(((a[:, 2] > 0) & (a[:, 4] == tr)).sum())}", flush=True)


if __name__ == "__main__":
    main()
