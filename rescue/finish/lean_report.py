"""Finishing flip retries as they fail, on a SAMPLE of ordinary hard shots.

    python rescue/finish/lean_report.py 108

The sample is the first 400 hard shots by shot number (chosen without the
truth). For each, run.py (kind 'lean') redid the first attempt and the first
10 flip retries and applied FINISH to every one that failed.
The truth is used only to count wrong classes.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
import lib  # noqa: E402
from lib import SETS, answers, by_gid, chain_work, lab, load, pick  # noqa: E402

name = sys.argv[1]
code, p, shots = lib.parse_set(name)
R = lab.records(code, p, shots=shots, seed=lib.SEED)
lean = load("lean", code, p)
main = by_gid(load("main", code, p))
N = len(lean[0]["ids"]) - 1
true = R.true_cls                                   # scoring only
print(f"=== {code} p={p}: sample of {len(lean)} hard shots (the first by shot number); first {N} retries redone; "
      f"{sum(x['gid'] in main for x in lean)} of them are no-answer shots")

print("\n--- accuracy of each KIND of answer on these shots (every answer counted) ---")
conv = [(x["gid"], t) for x in lean for t in R.hard[x["gid"]]["trials"][:N] if t["ok"]]
print(f"ordinary flip retries that converged      : {len(conv):>5} answers of {N * len(lean)} retries, "
      f"{sum(t['cls'] != true[g] for g, t in conv)} in the wrong class")
allconv = [(x["gid"], t) for x in lean for t in R.hard[x["gid"]]["trials"] if t["ok"]]
print(f"   (all 100 retries of these shots        : {len(allconv):>5} answers, "
      f"{sum(t['cls'] != true[g] for g, t in allconv)} in the wrong class)")
for L in sorted(lean[0]["chains"], reverse=True):
    for Rr in (1, 2, 3) if L == 100 else (1, 3, 5, 10):
        f1 = [(x["gid"], x["chains"][L][0]) for x in lean]
        ok1 = [(g, c) for g, c in f1 if c["ok"] and len(c["hist"]) <= Rr]
        fr = [(x["gid"], c) for x in lean for c in x["chains"][L][1:] if c is not None]
        okr = [(g, c) for g, c in fr if c["ok"] and len(c["hist"]) <= Rr]
        print(f"limit {L:>3}, {Rr:>2} round(s): finished FIRST ATTEMPT: {len(ok1):>4} answers of {len(f1)} "
              f"({100 * len(ok1) / len(f1):.0f}%), {sum(c['cls'] != true[g] for g, c in ok1)} wrong | "
              f"finished FAILED RETRIES: {len(okr):>5} answers of {len(fr)} ({100 * len(okr) / len(fr):.0f}%), "
              f"{sum(c['cls'] != true[g] for g, c in okr)} wrong")

print("\n--- lean schedules on the sample (per hard shot; truth only for the 'wrong' counts) ---")


def lean_schedule(L, Rr, finish_first=True, finish_retries=True, n_first=N):
    stage = {"first attempt finished": [0, 0], "first wave: converged retry or finished retry": [0, 0],
             "remaining retries": [0, 0], "rescue": [0, 0], "no answer": [0, 0]}
    runs = steps = 0.0
    for x in lean:
        g = x["gid"]
        trials = R.hard[g]["trials"]
        r_ = st = 0
        ans = None
        if finish_first:
            c = x["chains"][L][0]
            h = [k[0] for k in c["hist"][:Rr]]
            r_, st = r_ + len(h), st + sum(h)
            if c["ok"] and len(c["hist"]) <= Rr:
                ans, key = (c["cost"], c["cls"]), "first attempt finished"
        if ans is None:
            cands = []
            for k in range(1, n_first + 1):
                t = trials[k - 1]
                r_, st = r_ + 1, st + t["steps"]
                if t["ok"]:
                    cands.append((t["cost"], t["cls"]))
                elif finish_retries:
                    c = x["chains"][L][k]
                    h = [q[0] for q in c["hist"][:Rr]]
                    r_, st = r_ + len(h), st + sum(h)
                    if c["ok"] and len(c["hist"]) <= Rr:
                        cands.append((c["cost"], c["cls"]))
            if cands:
                ans, key = min(cands), "first wave: converged retry or finished retry"
        if ans is None:
            rest = trials[n_first:]
            r_, st = r_ + len(rest), st + sum(t["steps"] for t in rest)
            cands = [(t["cost"], t["cls"]) for t in rest if t["ok"]]
            if cands:
                ans, key = min(cands), "remaining retries"
        if ans is None and g in main:
            a = pick(answers(main[g], 100, 3), "cost")
            w = chain_work(main[g], 100, 3)
            r_, st = r_ + w[0], st + w[1]
            if a is not None:
                ans, key = (a["cost"], a["cls"]), "rescue"
        if ans is None:
            key = "no answer"
        stage[key][0] += 1
        stage[key][1] += int(ans is None or ans[1] != true[g])
        runs, steps = runs + r_, steps + st
    fails = sum(v[1] for v in stage.values())
    return stage, runs / len(lean), steps / len(lean), fails


ref_runs = np.mean([len(R.hard[x["gid"]]["trials"]) for x in lean])
ref_steps = np.mean([sum(t["steps"] for t in R.hard[x["gid"]]["trials"]) for x in lean])
ref_fail_s = sum(bool(R.fail_serial[x["gid"]]) for x in lean)
ref_fail_m = sum(bool(R.fail_mincost[x["gid"]]) for x in lean)
print(f"BP-SF on these {len(lean)} hard shots: {ref_runs:.0f} retry runs, {ref_steps:.0f} retry steps per hard shot; "
      f"failures {ref_fail_s} (repository rule), {ref_fail_m} (lowest cost)")
for label, kw in (
        (f"STAGED BP-SF, no FINISH: {N} retries, then the other {100 - N}, then rescue", dict(finish_first=False, finish_retries=False)),
        (f"finish 1st attempt; {N} retries; other {100 - N}; rescue", dict(finish_first=True, finish_retries=False)),
        (f"finish 1st attempt; {N} retries each finished if it fails; other {100 - N}; rescue", dict()),
        (f"no 1st-attempt finish; {N} retries each finished if it fails; other {100 - N}; rescue", dict(finish_first=False)),
        ("finish 1st attempt; 5 retries each finished if it fails; other 95; rescue", dict(n_first=5)),
):
    for L, Rr in ((100, 1), (100, 3), (20, 5)):
        if L not in lean[0]["chains"]:
            continue
        if not kw.get("finish_first", True) and not kw.get("finish_retries", True) and (L, Rr) != (100, 1):
            continue
        stage, runs, steps, fails = lean_schedule(L, Rr, **kw)
        print(f"{label} [limit {L}, {Rr} round(s)]")
        print(f"      after the first attempt: {runs:5.1f} runs, {steps:6.0f} steps per hard shot; failures {fails}; "
              + "; ".join(f"{k}: {v[0]} ({v[1]} wrong)" for k, v in stage.items() if v[0]))
