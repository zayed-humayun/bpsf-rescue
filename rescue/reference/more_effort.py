"""Reference bar: BP-SF with MORE OF ITS OWN EFFORT on the no-answer shots.

A no-answer shot is one where the first BP attempt and all 100 flip retries
failed to converge within 100 steps (the decoder knows this; no truth needed).
For each such shot of a cached record set this script tries, separately:

  wave 2, wave 3   100 more ordinary BP-SF retries each, 100-step limit, flip
                   sets drawn by lab.trial_sets from the SAME oscillation counts
                   with a different seed (seed + 7919 and seed + 2*7919)
  longer limit     the SAME 101 runs (first attempt + the 100 recorded flip
                   sets) allowed to go on to 400 steps. BP is deterministic, so
                   the run with a 400-step limit is the recorded run continued;
                   the step at which it converges tells what a 200-step limit
                   would have given.
  first attempt    alone, allowed 1000 steps (what plain BP1000 gives)

    python rescue/reference/more_effort.py CODE PART NPARTS [LIMIT]

Everything a retry returns is stored (ok, steps, class, cost); the scoring is
done by rescue/reference/summary.py. No truth is read here.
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

WAVE_SEED = 7919


def retries(P, bp, s, sets):
    out = []
    for pos in sets:
        ok, steps, idx = lab.run_retry(P, bp, s, pos)
        if ok:
            assert np.array_equal(P.syndrome_of(idx), s)
        out.append(dict(ok=ok, steps=int(steps), cls=P.cls_of(idx) if ok else -1,
                        cost=P.cost_of(idx) if ok else np.inf))
    return out


def main():
    code, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    p, shots, rec_seed, OUT = refcfg.cfg(code)     # default: p = 0.003, seed 1 (see refcfg.py)
    P = lab.Problem(code, p)
    R = lab.records(code, p, shots=shots, seed=rec_seed)
    noans = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    ids = noans[part::nparts][:limit]
    bp100, bp400, bp1000 = P.new_bp(), P.new_bp(max_iter=400), P.new_bp(max_iter=1000)
    res, start = {}, time.time()
    for k, g in enumerate(ids):
        s = R.syndrome(g, P.m)
        out1, t1, ok1 = lab.run_bp(bp100, s)
        assert not ok1 and t1 == 100
        osc = np.array(bp100.oscillation_counts)
        seed = R.seed_of(g)
        cands, sets = lab.trial_sets(P, osc, seed)
        # the regenerated flip sets must be the recorded ones
        assert sets == [tuple(int(x) for x in t["pos"]) for t in R.hard[g]["trials"]]
        r = {}
        for w in (2, 3):
            _, sets_w = lab.trial_sets(P, osc, seed + WAVE_SEED * (w - 1))
            r[f"wave{w}"] = retries(P, bp100, s, sets_w)
            r[f"wave{w}_dup"] = len(set(sets_w) & set(sets))   # flip sets already tried in wave 1
        # the same 101 runs with a 400-step limit
        o, t, ok = lab.run_bp(bp400, s)
        idx = np.flatnonzero(o)
        if ok:
            assert np.array_equal(P.syndrome_of(idx), s)
        r["long_first"] = dict(ok=ok, steps=int(t), cls=P.cls_of(idx) if ok else -1,
                               cost=P.cost_of(idx) if ok else np.inf)
        r["long"] = retries(P, bp400, s, sets)
        for t_ in [r["long_first"]] + r["long"]:   # they all failed at 100 steps in the record
            assert t_["steps"] > 100
        o, t, ok = lab.run_bp(bp1000, s)
        idx = np.flatnonzero(o)
        if ok:
            assert np.array_equal(P.syndrome_of(idx), s)
        r["first1000"] = dict(ok=ok, steps=int(t), cls=P.cls_of(idx) if ok else -1,
                              cost=P.cost_of(idx) if ok else np.inf)
        res[g] = r
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(ids)}  {time.time() - start:.0f} s", flush=True)
    tag = f"more_{code}_{part}of{nparts}" + ("_sample" if limit else "")
    with open(f"{OUT}/{tag}.pkl", "wb") as f:
        pickle.dump(res, f)
    na = lambda key: sum(any(t["ok"] for t in r[key]) for r in res.values())
    print(f"{tag}: {len(ids)} no-answer shots in {time.time() - start:.0f} s | answered by wave 2: {na('wave2')}, "
          f"wave 3: {na('wave3')}, 400-step limit: "
          f"{sum(r['long_first']['ok'] or any(t['ok'] for t in r['long']) for r in res.values())}", flush=True)


if __name__ == "__main__":
    main()
