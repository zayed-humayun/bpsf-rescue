"""Report for snap.py: finishing several snapshots of the first attempt.

    python rescue/finish/snap_report.py 108

The truth is used only to count wrong classes.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
import lib  # noqa: E402
from lib import SETS, lab, load  # noqa: E402

name = sys.argv[1]
code, p, shots = lib.parse_set(name)
R = lab.records(code, p, shots=shots, seed=lib.SEED)
snap = load("snap", code, p)
true = R.true_cls                                   # scoring only
Ts = sorted(snap[0]["snaps"])
n = len(snap)
print(f"=== {code} p={p}: the first {n} hard shots by shot number; snapshots of the first attempt at steps {Ts}; "
      f"each finished with ONE residual run (limit 100)")
for T in Ts:
    ok = [x for x in snap if x["snaps"][T]["ok"]]
    print(f"snapshot at step {T:>3}: unsatisfied checks median {np.median([x['snaps'][T]['unsat'] for x in snap]):.0f}; "
          f"finished {len(ok)} of {n} ({100 * len(ok) / n:.0f}%), wrong class {sum(x['snaps'][T]['cls'] != true[x['gid']] for x in ok)}")
for lim in (20, 100):
    for use in ([100], [85, 100], [70, 85, 100], Ts):
        ans = wrong = both = wrong_both = wrong_s = wrong_m = 0
        steps = 0
        for x in snap:
            g = x["gid"]
            c = [(x["snaps"][T]["cost"], x["snaps"][T]["cls"]) for T in use
                 if x["snaps"][T]["ok"] and x["snaps"][T]["steps"] <= lim]
            steps += sum(min(x["snaps"][T]["steps"], lim) for T in use)
            if not c:
                continue
            ans += 1
            w = min(c)[1] != true[g]
            wrong += w
            a_s, a_m = R.answer(g, "serial"), R.answer(g, "mincost")
            if a_s is not None:
                both += 1
                wrong_both += w
                wrong_s += a_s[1] != true[g]
                wrong_m += a_m[1] != true[g]
        print(f"limit {lim:>3}, snapshots {str(use):<22}: answers {ans:>4} of {n} hard shots ({100 * ans / n:.0f}%), wrong class {wrong} "
              f"| where BP-SF answers too ({both}): snapshot answer wrong {wrong_both}, BP-SF wrong {wrong_s} (repository rule) / "
              f"{wrong_m} (lowest cost) | {steps / n:.0f} residual steps per hard shot")
