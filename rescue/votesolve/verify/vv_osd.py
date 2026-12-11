"""Control on ALL no-answer shots of a set: the authors' BP-OSD setting from the
ldpc package (min-sum BP, 1000 steps, OSD-CS order 10; see test.py) used as the
fallback, and the same with 100 BP steps. Syndromes only; scored in vv_score2.

    python rescue/votesolve/verify/vv_osd.py CODE P SHOTS SEED [limit]
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
import lab  # noqa: E402

if __name__ == "__main__":
    from ldpc import BpOsdDecoder
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
    P = lab.Problem(code, p)
    ids = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])][:limit]
    out = {}
    for name, it in (("ldpc BP1000 + OSD-CS10", 1000), ("ldpc BP100 + OSD-CS10", 100)):
        dec = BpOsdDecoder(P.H, channel_probs=P.priors, max_iter=it, bp_method="ms",
                           ms_scaling_factor=0, osd_method="osd_cs", osd_order=10)
        t0 = time.time()
        res = {}
        for g in ids:
            s = R.syndrome(g, P.m)
            idx = np.flatnonzero(np.asarray(dec.decode(s)))
            assert np.array_equal(P.syndrome_of(idx), s)
            res[g] = dict(cls=P.cls_of(idx), cost=P.cost_of(idx))
        out[name] = res
        print(f"{name}: {len(ids)} shots, {1000 * (time.time() - t0) / max(1, len(ids)):.0f} ms per shot", flush=True)
    with open(os.path.join(HERE, "out", f"osd_{code}_p{p}_n{shots}_s{seed}.pkl"), "wb") as f:
        pickle.dump(out, f)
