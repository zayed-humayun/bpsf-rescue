"""Offline: paired comparison of orderings (each solved with all singles) against
the plain vote order A1, from the answers stored by vs_ablate.py. Scoring only.

    python rescue/votesolve/vs_pairs.py
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os
import pickle
import sys

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402

SETS = [("108", 0.003, 40000, 1), ("144", 0.003, 20000, 1), ("72", 0.003, 150000, 1)]
REF = "A1 votes of all attempts"
OTHERS = ["A0", "B1", "B5 summed beliefs clipped to +-2", "B6", "D3", "A4", "G1"]

if __name__ == "__main__":
    tot = {}
    for code, p, shots, seed in SETS:
        R = lab.records(code, p, shots=shots, seed=seed)
        with open(os.path.join(vs_lib.HERE, f"ablate_{code}_p{p}_n{shots}_s{seed}.pkl"), "rb") as f:
            res = pickle.load(f)
        ids = sorted(res)
        names = [k for k in res[ids[0]] if not k.startswith("_")]
        ok = lambda nm, sw, g: res[g][nm][sw][1] == int(R.true_cls[g])
        print(f"code {code}: {len(ids)} no-answer shots; reference = '{REF}' + all singles: "
              f"{sum(ok(REF, 'all', g) for g in ids)} right")
        for key in OTHERS:
            nm = next(n for n in names if n.startswith(key))
            only_new = sum(ok(nm, "all", g) and not ok(REF, "all", g) for g in ids)
            only_ref = sum(ok(REF, "all", g) and not ok(nm, "all", g) for g in ids)
            t = tot.setdefault(nm, [0, 0, 0])
            t[0] += only_new; t[1] += only_ref; t[2] += sum(ok(nm, "all", g) for g in ids)
            print(f"   {nm:<68} right {sum(ok(nm, 'all', g) for g in ids):>4}   only it right {only_new:>3}, "
                  f"only reference right {only_ref:>3}, p = {lab.mcnemar(only_new, only_ref):.3g}")
        # more search on the reference order
        for sw in ("cs60", "all_x5"):
            only_new = sum(ok(REF, sw, g) and not ok(REF, "all", g) for g in ids)
            only_ref = sum(ok(REF, "all", g) and not ok(REF, sw, g) for g in ids)
            t = tot.setdefault("A1 with search " + sw, [0, 0, 0])
            t[0] += only_new; t[1] += only_ref; t[2] += sum(ok(REF, sw, g) for g in ids)
            print(f"   {'A1 with search ' + sw:<68} right {sum(ok(REF, sw, g) for g in ids):>4}   only it right {only_new:>3}, "
                  f"only reference right {only_ref:>3}, p = {lab.mcnemar(only_new, only_ref):.3g}")
    print("pooled over the three record sets (each ordering against the reference):")
    for nm, (a, b, r) in tot.items():
        print(f"   {nm:<68} right {r:>4}   only it right {a:>3}, only reference right {b:>3}, p = {lab.mcnemar(a, b):.3g}")
