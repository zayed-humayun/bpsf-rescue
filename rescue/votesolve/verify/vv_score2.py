"""Head to head on ALL no-answer shots of a set: the idea (pass A of vv_run.py)
against the ldpc package's BP-OSD used as the fallback (vv_osd.py).
The truth is used here for scoring only.

    python rescue/votesolve/verify/vv_score2.py CODE P SHOTS SEED
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import os
import pickle
import sys

sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab  # noqa: E402
from vv_score import IDEA, load  # noqa: E402

if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
    P = lab.Problem(code, p)
    A = load(os.path.join(HERE, "out", f"{code}_p{p}_n{shots}_s{seed}"), "A")
    with open(os.path.join(HERE, "out", f"osd_{code}_p{p}_n{shots}_s{seed}.pkl"), "rb") as f:
        osd = pickle.load(f)
    base = R.fail_serial
    for name, res in osd.items():
        ids = sorted(g for g in res if g in A)
        fi, fo = base.copy(), base.copy()
        for g in ids:
            fi[g] = A[g][IDEA]["cls"] != int(R.true_cls[g])
            fo[g] = res[g]["cls"] != int(R.true_cls[g])
        print(f"{code} p={p} seed {seed}: {len(ids)} no-answer shots; idea right {sum(not fi[g] for g in ids)}, "
              f"{name} right {sum(not fo[g] for g in ids)}")
        print("    whole decoder: ", end="")
        lab.compare(fo, base, P.d, label="BP-SF then " + name, base_label="repo BP-SF")
        print("    head to head:  ", end="")
        lab.compare(fi, fo, P.d, label="idea", base_label=name)
