"""Report for polish.py. Truth used only to score.

    python rescue/finish/polish_report.py 108
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
import lib  # noqa: E402
from lib import answers, lab, load  # noqa: E402

name = sys.argv[1]
code, p, shots = lib.parse_set(name)
R = lab.records(code, p, shots=shots, seed=lib.SEED)
main = load("main", code, p)
pol = lib.by_gid(load("polish", code, p))
true = R.true_cls                                   # scoring only
rows = [r for x in pol.values() for r in x["rows"]]
print(f"=== {code} p={p}: {len(main)} no-answer shots; {len(rows)} polish runs "
      f"({np.mean([len(x['rows']) for x in pol.values()]):.1f} per shot)")
for q in sorted({r["q"] for r in rows}):
    rq = [r for r in rows if r["q"] == q]
    ok = [r for r in rq if r["ok"]]
    print(f"Q = {q}: converged {len(ok)} of {len(rq)} ({100 * len(ok) / max(len(rq), 1):.0f}%), median {np.median([r['steps'] for r in ok]) if ok else 0:.0f} steps; "
          f"cheaper than the answer it started from: {sum(r['cost'] < r['src_cost'] - 1e-9 for r in ok)}, "
          f"same cost: {sum(abs(r['cost'] - r['src_cost']) <= 1e-9 for r in ok)}, dearer: {sum(r['cost'] > r['src_cost'] + 1e-9 for r in ok)}; "
          f"class changed: {sum(r['cls'] != r['src_cls'] for r in ok)}")


def score(label, fn):
    ans = right = 0
    for s in main:
        c = fn(s)
        if c:
            ans += 1
            right += min(c)[1] == true[s["gid"]]
    print(f"{label:<70}: {ans:>4} answered {right:>4} right {ans - right:>3} wrong")
    return right


cfgs = [(L, max(len(c["hist"]) for s in main for c in s["chains"][L])) for L in sorted(main[0]["chains"], reverse=True)]
base = lambda s, cf: [(a["cost"], a["cls"]) for L, Rr in cf for a in answers(s, L, Rr)]
polq = lambda s, qs, src=None: [(r["cost"], r["cls"]) for r in pol[s["gid"]]["rows"]
                                if r["ok"] and r["q"] in qs and (src is None or r["src_L"] in src)]
print("pick = lowest cost among the listed answers")
score("FINISH limit 100, 3 rounds", lambda s: base(s, [(100, 3)]))
score("FINISH limit 100/3 rounds + limit 20/10 rounds pooled", lambda s: base(s, cfgs))
for qs in ([0.05], [0.2], [0.05, 0.2]):
    score(f"   + POLISH with Q in {qs}", lambda s: base(s, cfgs) + polq(s, qs))
    score(f"   POLISHED answers only, Q in {qs}", lambda s: polq(s, qs))
# perfect-picker bound with the polished answers included (uses truth: a bound)
orc = sum(any(c[1] == true[s["gid"]] for c in base(s, cfgs) + polq(s, [0.05, 0.2])) for s in main)
print(f"perfect picker over finished + polished answers (bound): {orc} right")
