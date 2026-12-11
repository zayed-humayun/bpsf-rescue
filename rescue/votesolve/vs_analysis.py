"""Why does the vote order + all-singles search work?  ANALYSIS ONLY: this script
looks at the true faults. It is not a decoder and nothing here feeds a decoder.

For each no-answer shot and for two column orders (BP-OSD's order = the first
attempt's beliefs; the vote order) it counts how many of the TRUE faults were
not among the chosen (independent) columns of the solve:
  0 missing  -> the plain solve returns exactly the true faults
  1 missing  -> switching that one column on gives the true faults, so the
                all-singles search finds an answer at least as cheap
  2+ missing -> singles cannot reach the true faults (pairs or more are needed)

    python rescue/votesolve/vs_analysis.py 108 0.003 40000 1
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
from vs_lib import order_by  # noqa: E402

if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    S = vs_lib.Solver(P)
    cdir = vs_lib.cache_dir(code, p, shots, seed)
    ids = vs_lib.no_answer_ids(R)
    with open(os.path.join(vs_lib.HERE, f"decoders_{code}_p{p}_n{shots}_s{seed}.pkl"), "rb") as f:
        dec = pickle.load(f)
    rows = []
    for g in ids:
        sh = vs_lib.load_shot(cdir, g)
        s, G, llr1 = sh["s"], sh["G"], sh["llr1"]
        votes = G.sum(axis=0).astype(np.int64)
        true = np.asarray(R.true_err[g], dtype=np.int64)
        rec = dict(gid=g, weight=len(true), unvoted=int((votes[true] == 0).sum()), voted=int((votes > 0).sum()))
        for key, order in (("bp", np.argsort(llr1, kind="stable")), ("vote", order_by(votes, llr1))):
            e = vs_lib.eliminate(S.Hd, s, order, S.rank)
            chosen = np.zeros(P.n, bool)
            chosen[order[e.piv_col]] = True
            pos = np.empty(P.n, np.int64)
            pos[order] = np.arange(P.n)
            rec["miss_" + key] = int((~chosen[true]).sum())
            rec["lastpos_" + key] = int(pos[true].max()) if len(true) else 0
        for key, nm in (("bp", "control: OSD + all singles, first attempt's beliefs"),
                        ("vote", "vote-ordered solve + all singles")):
            a = dec[g][nm]["ans"]
            rec["right_" + key] = a["cls"] == int(R.true_cls[g])
            rec["dcost_" + key] = a["cost"] - float(R.true_cost[g])
        rows.append(rec)
    N = len(rows)
    print(f"code {code}, p={p}, seed {seed}: {N} no-answer shots. True faults per shot: median "
          f"{np.median([r['weight'] for r in rows]):.0f}; faults with at least one vote: median "
          f"{np.median([r['voted'] for r in rows]):.0f} of {P.n}; true faults with NO vote: median "
          f"{np.median([r['unvoted'] for r in rows]):.0f}, none in {sum(r['unvoted'] == 0 for r in rows)} shots")
    for key, label in (("bp", "BP-OSD's order (first attempt's beliefs)"), ("vote", "vote order")):
        print(f"\n{label}: true faults missing from the chosen columns")
        print(f"  {'missing':<10}{'shots':>6}{'right after all singles':>26}")
        for k, lab_k in ((0, "0"), (1, "1"), (2, "2"), (3, "3 or more")):
            sel = [r for r in rows if (r["miss_" + key] == k if k < 3 else r["miss_" + key] >= 3)]
            print(f"  {lab_k:<10}{len(sel):>6}{sum(r['right_' + key] for r in sel):>26}")
        print(f"  position in the order of the LAST true fault: median "
              f"{np.median([r['lastpos_' + key] for r in rows]):.0f}")
        wrong = [r for r in rows if not r["right_" + key]]
        print(f"  wrong answers after all singles: {len(wrong)}; of these the answer is cheaper than the true faults in "
              f"{sum(r['dcost_' + key] < -1e-6 for r in wrong)}, dearer in {sum(r['dcost_' + key] > 1e-6 for r in wrong)}")
        rightr = [r for r in rows if r["right_" + key]]
        print(f"  right answers: {len(rightr)}; cheaper than the true faults in "
              f"{sum(r['dcost_' + key] < -1e-6 for r in rightr)}, same cost in "
              f"{sum(abs(r['dcost_' + key]) <= 1e-6 for r in rightr)}, dearer in {sum(r['dcost_' + key] > 1e-6 for r in rightr)}")
