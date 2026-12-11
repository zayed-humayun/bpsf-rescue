"""Audit of the developer's SAVED seed-1 output with independent scoring code.
Checks every stored finished answer against the syndrome, recomputes class and
cost, and rebuilds the whole-decoder failure flags and the work numbers.
Truth is used only to set failure flags."""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import pickle
import sys

import numpy as np

sys.path.insert(0, ROOT)
import lab  # noqa: E402

SETS = {"108": ("108", 0.003, 40000), "144": ("144", 0.003, 20000), "72": ("72", 0.003, 150000), "72b": ("72", 0.002, 300000)}
for name in sys.argv[1:]:
    code, p, shots = SETS[name]
    R = lab.records(code, p, shots=shots, seed=1, verbose=False)
    P = lab.Problem(code, p)
    dev = pickle.load(open(ROOT + f"/rescue/finish/out/main_{code}_p{p}.pkl", "rb"))
    noans = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[int(g)]["trials"])]
    assert [d["gid"] for d in dev] == noans, "shot list differs from the no-answer shots"
    assert len({d["gid"] for d in dev}) == len(dev), "a shot is counted twice"
    nsol = bad = 0
    safe, best = R.fail_serial.copy(), R.fail_mincost.copy()
    runs = steps = wait = 0
    answered = right = 0
    for d in dev:
        g = d["gid"]
        s = R.syndrome(g, P.m)
        assert len(d["chains"][100]) == len(R.hard[g]["trials"]) + 1
        pick = None
        longest = 0
        for c in d["chains"][100]:
            h = [x[0] for x in c["hist"][:3]]
            runs += len(h)
            steps += sum(h)
            longest = max(longest, sum(h))
            if c["ok"] and len(c["hist"]) <= 3:
                nsol += 1
                ok = (np.array_equal(P.syndrome_of(c["sol"]), s) and P.cls_of(c["sol"]) == c["cls"]
                      and abs(P.cost_of(c["sol"]) - c["cost"]) < 1e-9)
                bad += not ok
                if pick is None or c["cost"] < pick[0]:
                    pick = (c["cost"], c["cls"])
        wait += longest
        f = pick is None or pick[1] != int(R.true_cls[g])      # truth: scoring only
        answered += pick is not None
        right += not f
        safe[g] = f
        best[g] = f
    print(f"=== {code} p={p} seed 1: {len(dev)} no-answer shots; stored finished answers checked: {nsol}, bad: {bad}; "
          f"rescue answered {answered}, right {right}, wrong {answered - right}")
    lab.compare(safe, R.fail_serial, P.d, "SAFEST vs repository BP-SF".ljust(36), "BP-SF")
    lab.compare(safe, R.fail_mincost, P.d, "SAFEST vs lowest-cost BP-SF".ljust(36), "mincost")
    lab.compare(best, R.fail_serial, P.d, "BEST vs repository BP-SF".ljust(36), "BP-SF")
    lab.compare(best, R.fail_mincost, P.d, "BEST vs lowest-cost BP-SF".ljust(36), "mincost")
    w = R.work()
    print(f"extra work per shot (all shots): {runs / shots:+.3f} runs, {steps / shots:+.1f} steps, wait {wait / shots:+.2f} | "
          f"per no-answer shot: {runs / len(dev):.0f} runs, {steps / len(dev):.0f} steps | BP-SF itself: {w['runs']:.2f} runs, "
          f"{w['steps']:.1f} steps, wait {w['wait_mean']:.2f}", flush=True)
