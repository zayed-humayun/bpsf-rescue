"""Offline: cheapest answer over SEVERAL orderings (each one solve + all singles).
Reads the answers stored by vs_ablate.py; the choice between answers uses their
cost only. The truth is used at the end to count right answers.

    python rescue/votesolve/vs_ensemble.py 108 0.003 40000 1
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os
import pickle
import sys

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402

SETS = {
    "vote order alone (A1)": ["A1"],
    "vote order + BP-OSD's order (A1, A0)": ["A1", "A0"],
    "vote order + mean fault probability (A1, B6)": ["A1", "B6"],
    "vote order + anchored (A1, G1)": ["A1", "G1"],
    "vote order + clipped beliefs + mean probability (A1, B5 +-2, B6)": ["A1", "B5 summed beliefs clipped to +-2", "B6"],
    "five orders (A1, A0, B6, G1, D3)": ["A1", "A0", "B6", "G1", "D3"],
    "every ordering in the ablation table": None,
}

if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    R = lab.records(code, p, shots=shots, seed=seed)
    with open(os.path.join(vs_lib.HERE, f"ablate_{code}_p{p}_n{shots}_s{seed}.pkl"), "rb") as f:
        res = pickle.load(f)
    ids = sorted(res)
    names = [k for k in res[ids[0]] if not k.startswith("_")]
    print(f"code {code}, p={p}, seed {seed}: {len(ids)} no-answer shots; right answers when the cheapest answer over "
          f"several solves (each + all singles) is returned")
    for label, keys in SETS.items():
        use = names if keys is None else [n for n in names if any(n.startswith(k) for k in keys)]
        pick = {g: min((res[g][n]["all"][:2] for n in use if n in res[g]), key=lambda t: t[0]) for g in ids}   # no truth
        right = sum(pick[g][1] == int(R.true_cls[g]) for g in ids)
        cheaper = sum(pick[g][1] != int(R.true_cls[g]) and pick[g][0] < R.true_cost[g] - 1e-6 for g in ids)
        print(f"  {label:<66} solves {len(use):>3}   right {right:>4}   wrong but cheaper than the truth {cheaper}")
