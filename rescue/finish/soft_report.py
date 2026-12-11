"""Report for soft.py (FINISH with a soft guess). Truth used only to score.

    python rescue/finish/soft_report.py 108
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys

sys.path.insert(0, ROOT + "/rescue/finish")
import lib  # noqa: E402
from lib import SETS, lab, load  # noqa: E402

name = sys.argv[1]
code, p, shots = lib.parse_set(name)
R = lab.records(code, p, shots=shots, seed=lib.SEED)
soft = load("soft", code, p)
true = R.true_cls                                   # scoring only
print(f"=== {code} p={p}: {len(soft)} no-answer shots, the {len(soft[0]['best'])} best failed guesses finished, limit 100")
print("    Q = probability given to 'undo this fault of the guess' in the residual run (plain FINISH: the fault's own prior)")
pool3 = {}
for q in soft[0]["chains"]:
    for Rr in (1, 2, 3):
        ans = right = steps = 0
        for x in soft:
            c = [(ch["cost"], ch["cls"]) for ch in x["chains"][q] if ch["ok"] and len(ch["hist"]) <= Rr]
            steps += sum(sum(ch["hist"][:Rr]) for ch in x["chains"][q])
            if Rr == 3:
                pool3.setdefault(x["gid"], []).extend(c)
            if c:
                ans += 1
                right += min(c)[1] == true[x["gid"]]
        print(f"Q = {str(q or 'prior'):<6} {Rr} round(s): {ans:>4} answered {right:>4} right {ans - right:>3} wrong | "
              f"{steps / len(soft):.0f} steps per no-answer shot")
ans = sum(bool(v) for v in pool3.values())
right = sum(bool(v) and min(v)[1] == true[g] for g, v in pool3.items())
print(f"all Q pooled, 3 rounds, lowest cost: {ans} answered {right} right {ans - right} wrong")
