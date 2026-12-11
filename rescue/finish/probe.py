"""Timing probe on a few no-answer shots (truth not used)."""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys
import time

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
from core import Finisher, lab, pack_chain  # noqa: E402

code, p, shots, nshot = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
R = lab.records(code, p, shots=shots, seed=1)
F = Finisher(code, p)
P = F.P
noans = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
print(code, "no-answer shots", len(noans))
for gid in noans[:nshot]:
    s = R.syndrome(gid, P.m)
    F.memo.clear()
    t0 = time.time()
    g0, t1, ok1, osc = F.first_attempt(s)
    cands, sets = lab.trial_sets(P, osc, R.seed_of(gid))
    guesses = [g0] + [F.retry(s, pos)[0] for pos in sets]
    t_regen = time.time() - t0
    unsat = np.array([int((F.syn(g) ^ s).sum()) for g in guesses])
    line = f"shot {gid}: regen {t_regen:.1f}s unsat min/med {unsat.min()}/{np.median(unsat):.0f} |"
    for L, Rmax in ((100, 10), (50, 10), (20, 10)):
        t0 = time.time()
        runs0 = sum(len(v) for v in F.memo.values())
        ch = [F.chain(s, g, Rmax, L) for g in guesses]
        dt = time.time() - t0
        conv_round = [len(c["hist"]) if c["stop"] == "ok" else 0 for c in ch]
        stuck = sum(c["stop"] == "stuck" for c in ch)
        nominal = sum(len(c["hist"]) for c in ch)
        line += (f" L={L}: {dt:.1f}s ok by round 1/2/3/5/10 = "
                 + "/".join(str(sum(0 < c <= k for c in conv_round)) for k in (1, 2, 3, 5, 10))
                 + f" stuck {stuck} runs {nominal} |")
    print(line, flush=True)
