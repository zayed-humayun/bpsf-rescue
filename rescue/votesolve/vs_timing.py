"""Wall time of the non-BP work of the vote-ordered solve, next to BP itself,
measured in the same process at the same moment (the machine is shared).

    python rescue/votesolve/vs_timing.py 108 0.003 40000 1 [shots to time]
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402
from vs_lib import order_by  # noqa: E402

if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    k = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    S = vs_lib.Solver(P)
    bp = P.new_bp()
    cdir = vs_lib.cache_dir(code, p, shots, seed)
    ids = vs_lib.no_answer_ids(R)[:k]
    T = {x: [] for x in ("bp100", "order", "elim", "plain", "singles")}
    for g in ids:
        sh = vs_lib.load_shot(cdir, g)
        s, G, llr1 = sh["s"], sh["G"], sh["llr1"]
        t = time.perf_counter(); lab.run_bp(bp, s); T["bp100"].append(time.perf_counter() - t)
        t = time.perf_counter(); order = order_by(G.sum(axis=0).astype(np.int64), llr1); T["order"].append(time.perf_counter() - t)
        t = time.perf_counter(); e = vs_lib.eliminate(S.Hd, s, order, S.rank); T["elim"].append(time.perf_counter() - t)
        t = time.perf_counter(); vs_lib.solution0(e); T["plain"].append(time.perf_counter() - t)
        t = time.perf_counter(); vs_lib.sweep(e, P.w, lam1=-1); T["singles"].append(time.perf_counter() - t)
    med = {x: 1000 * float(np.median(v)) for x, v in T.items()}
    step = med["bp100"] / 100
    tot = med["order"] + med["elim"] + med["singles"]
    print(f"code {code}: {len(ids)} no-answer shots timed, medians. One BP run of 100 steps: {med['bp100']:.1f} ms "
          f"(one step {step:.3f} ms).")
    print(f"  count votes + sort {med['order']:.1f} ms | elimination {med['elim']:.1f} ms | read off plain answer "
          f"{med['plain']:.2f} ms | all-singles search {med['singles']:.1f} ms")
    print(f"  whole solve with all singles: {tot:.0f} ms = the time of about {tot / step:.0f} BP steps (numpy code against "
          f"the repository's C++ BP); matrix {P.m} x {P.n}, rank {S.rank}")
