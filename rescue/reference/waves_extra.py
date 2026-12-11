"""How much does one extra wave of 100 BP-SF retries give, and how noisy is it?

Waves 2 and 3 (more_effort.py) answered quite different numbers of no-answer
shots, so this draws more fresh waves (seed + k*7919 for wave k+1) to show the
spread. Same rules as more_effort.py: 100-step limit, flip sets from the
first attempt's oscillation counts, no truth read here.

    python rescue/reference/waves_extra.py CODE FIRST_WAVE LAST_WAVE     (e.g. 108 4 5)
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/reference")
import lab  # noqa: E402
import refcfg  # noqa: E402
from more_effort import WAVE_SEED, retries  # noqa: E402


def main():
    code, w0, w1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    p, shots, rec_seed, OUT = refcfg.cfg(code)
    P = lab.Problem(code, p)
    R = lab.records(code, p, shots=shots, seed=rec_seed)
    noans = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    bp = P.new_bp()
    res, start = {}, time.time()
    for g in noans:
        s = R.syndrome(g, P.m)
        _, t1, ok1 = lab.run_bp(bp, s)
        assert not ok1
        osc = np.array(bp.oscillation_counts)
        res[g] = {f"wave{w}": retries(P, bp, s, lab.trial_sets(P, osc, R.seed_of(g) + WAVE_SEED * (w - 1))[1])
                  for w in range(w0, w1 + 1)}
    with open(f"{OUT}/waves_{code}_{w0}to{w1}.pkl", "wb") as f:
        pickle.dump(res, f)
    print(f"waves_{code}_{w0}to{w1}: {len(noans)} no-answer shots in {time.time() - start:.0f} s | answered: " +
          ", ".join(f"wave {w}: {sum(any(t['ok'] for t in r[f'wave{w}']) for r in res.values())}"
                    for w in range(w0, w1 + 1)), flush=True)


if __name__ == "__main__":
    main()
