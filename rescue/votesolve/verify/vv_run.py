"""Independent check of lane 'votesolve' on fresh shots.

    python rescue/votesolve/verify/vv_run.py CODE P SHOTS SEED PASS [procs] [limit]

PASS A  regenerate the failed attempts of every no-answer shot (first attempt
        + BP-SF's retries, same flip sets as the record), let them vote, and
        solve with MY solver (vv_lib): vote order plain / + all singles,
        votes of first attempt + first 20 retries + all singles, and the same
        solve in the first attempt's belief order (OSD-0 / + all singles).
        Also runs the developer's solver on the same votes (do they agree?).
PASS B  controls that spend BP work instead of a solve, on the same shots:
          a1  patience: the first attempt continued to 1000 steps
          a2  patience: the first attempt and all retries continued to 200 steps
          b   a second wave of ordinary flip retries (fresh random flip sets)
          osd the authors' BP-OSD setting from the ldpc package
              (1000 BP steps + OSD-CS 10) as a fallback
'limit' = only the first so many no-answer shots in shot order (no truth).

Workers get (shot id, syndrome, seed, recorded flip sets) only. The truth is
read in score() after all decoding is done and cached.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/votesolve")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab  # noqa: E402
import vv_lib  # noqa: E402

_G = {}


def outdir(code, p, shots, seed):
    d = os.path.join(HERE, "out", f"{code}_p{p}_n{shots}_s{seed}")
    os.makedirs(d, exist_ok=True)
    return d


def init(code, p, which):
    P = lab.Problem(code, p)
    _G.update(P=P, bp=P.new_bp(), bpt=P.new_bp(), which=which)
    if which == "A":
        import vs_lib
        Hd = P.H.toarray().astype(np.uint8)
        _G.update(Hd=Hd, rank=vv_lib.rank_of(Hd), dev=vs_lib.Solver(P), vs_lib=vs_lib)
    else:
        from ldpc import BpOsdDecoder
        _G.update(bp1000=P.new_bp(max_iter=1000), bp200=P.new_bp(max_iter=200),
                  osd=BpOsdDecoder(P.H, channel_probs=P.priors, max_iter=1000, bp_method="ms",
                                   ms_scaling_factor=0, osd_method="osd_cs", osd_order=10))


def ans(P, s, idx):
    idx = np.asarray(idx, dtype=np.int64)
    assert np.array_equal(P.syndrome_of(idx), s), "answer does not explain the syndrome"
    return dict(cls=P.cls_of(idx), cost=P.cost_of(idx), wt=len(idx))


def job_A(args):
    gid, s, seed, rec_pos, path = args
    if os.path.exists(path):
        with open(path, "rb") as f:
            return gid, pickle.load(f)
    P, bp, bpt, Hd, rank = (_G[k] for k in ("P", "bp", "bpt", "Hd", "rank"))
    t0 = time.time()
    out1, t1, ok1 = lab.run_bp(bp, s)
    assert not ok1
    osc = np.array(bp.oscillation_counts)
    llr1 = np.array(bp.log_prob_ratios, dtype=np.float64)
    cands, sets = lab.trial_sets(P, osc, seed)
    same_sets = [tuple(x) for x in sets] == [tuple(int(v) for v in x) for x in rec_pos]
    votes = out1.astype(np.int64).copy()
    votes21 = None
    n_conv, bp_steps = 0, t1
    unsat = [int((P.syndrome_of(np.flatnonzero(out1)) != s).sum())]
    for k, pos in enumerate(sets):
        pos = np.asarray(pos, dtype=np.int64)
        out, st, ok = lab.run_bp(bpt, np.remainder(s + P.syndrome_of(pos), 2))
        n_conv += bool(ok)
        bp_steps += st
        g = out.astype(np.int64).copy()
        g[pos] = 1 - g[pos]
        votes += g
        unsat.append(int((P.syndrome_of(np.flatnonzero(g)) != s).sum()))
        if k == 19:
            votes21 = votes.copy()
    if votes21 is None:
        votes21 = votes.copy()
    t_bp = time.time() - t0
    res = dict(same_sets=same_sets, n_conv=n_conv, attempts=1 + len(sets), bp_steps=bp_steps,
               n_voted=int((votes > 0).sum()), unsat_min=min(unsat), t_bp=t_bp)
    t0 = time.time()
    order = vv_lib.vote_order(votes, llr1)
    r = vv_lib.solve(Hd, s, order, P.w, rank)
    res["t_solve"] = time.time() - t0
    res["looked"], res["n_candidates"], res["switched"] = r["looked"], r["n_candidates"], r["switched"]
    res["vote plain"] = ans(P, s, r["plain"])
    res["vote + all singles"] = ans(P, s, r["singles"])
    r21 = vv_lib.solve(Hd, s, vv_lib.vote_order(votes21, llr1), P.w, rank)
    res["vote (first 20 retries) + all singles"] = ans(P, s, r21["singles"])
    ro = vv_lib.solve(Hd, s, np.argsort(llr1, kind="stable"), P.w, rank)
    res["OSD-0, first attempt's beliefs"] = ans(P, s, ro["plain"])
    res["OSD + all singles, first attempt's beliefs"] = ans(P, s, ro["singles"])
    # the developer's solver on the same votes
    d = _G["dev"].solve(s, _G["vs_lib"].order_by(votes, llr1), lam1=-1)
    res["dev_same_answer"] = bool(np.array_equal(d["sol"], r["singles"]))
    res["dev_same_class"] = bool(d["cls"] == res["vote + all singles"]["cls"])
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    return gid, res


def job_B(args):
    gid, s, seed, rec_pos, path = args
    if os.path.exists(path):
        with open(path, "rb") as f:
            return gid, pickle.load(f)
    P, bp, bpt, bp1000, bp200, osd = (_G[k] for k in ("P", "bp", "bpt", "bp1000", "bp200", "osd"))
    out1, t1, ok1 = lab.run_bp(bp, s)
    assert not ok1
    osc = np.array(bp.oscillation_counts)
    cands, sets = lab.trial_sets(P, osc, seed)
    res = {}
    # a1: the first attempt continued to 1000 steps
    o, st, ok = lab.run_bp(bp1000, s)
    res["a1"] = dict(ans=ans(P, s, np.flatnonzero(o)) if ok else None, runs=0, steps=st - 100, wait=st - 100)
    # a2: every attempt continued to 200 steps (BP is deterministic: a rerun with
    # a larger limit is the same run continued). Lowest-cost converged answer.
    conv, extra, wait = [], 0, 0
    if ok and st <= 200:
        conv.append(ans(P, s, np.flatnonzero(o)))
    extra += min(st, 200) - 100
    wait = max(wait, min(st, 200) - 100)
    for pos in sets:
        pos = np.asarray(pos, dtype=np.int64)
        o2, st2, ok2 = lab.run_bp(bp200, np.remainder(s + P.syndrome_of(pos), 2))
        assert st2 > 100 or not ok2          # it did not converge within 100 steps
        extra += st2 - 100
        wait = max(wait, st2 - 100)
        if ok2:
            g = o2.copy()
            g[pos] = 1 - g[pos]
            conv.append(ans(P, s, np.flatnonzero(g)))
    res["a2"] = dict(ans=min(conv, key=lambda a: a["cost"]) if conv else None, first=conv[0] if conv else None,
                     n_conv=len(conv), runs=0, steps=extra, wait=wait)
    # b: a second wave of ordinary retries with fresh random flip sets
    _, sets2 = lab.trial_sets(P, osc, seed + 7919)
    conv, steps, wait = [], 0, 0
    for pos in sets2:
        okr, st, idx = lab.run_retry(P, bpt, s, pos)
        steps += st
        wait = max(wait, st)
        if okr:
            conv.append(ans(P, s, idx))
    res["b"] = dict(ans=min(conv, key=lambda a: a["cost"]) if conv else None, first=conv[0] if conv else None,
                    n_conv=len(conv), runs=len(sets2), steps=steps, wait=wait)
    # the authors' BP-OSD setting as a fallback
    t0 = time.time()
    o = np.asarray(osd.decode(s))
    res["osd"] = dict(ans=ans(P, s, np.flatnonzero(o)), ms=1000 * (time.time() - t0))
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    return gid, res


def run(code, p, shots, seed, which, procs=2, limit=None):
    R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
    P = lab.Problem(code, p)
    ids = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    if limit:
        ids = ids[:limit]
    od = outdir(code, p, shots, seed)
    jobs = [(g, R.syndrome(g, P.m), R.seed_of(g), [t["pos"] for t in R.hard[g]["trials"]],
             os.path.join(od, f"{which}_{g}.pkl")) for g in ids]
    t0 = time.time()
    with mp.Pool(procs, initializer=init, initargs=(code, p, which)) as pool:
        res = {}
        for k, (g, r) in enumerate(pool.imap_unordered(job_A if which == "A" else job_B, jobs, chunksize=1)):
            res[g] = r
            if (k + 1) % 20 == 0:
                print(f"  pass {which}: {k + 1}/{len(jobs)} shots, {time.time() - t0:.0f} s", flush=True)
    print(f"pass {which} on {code} p={p} n={shots} seed {seed}: {len(res)} no-answer shots, wall {time.time() - t0:.0f} s",
          flush=True)
    return res


if __name__ == "__main__":
    code, p, shots, seed, which = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    limit = int(sys.argv[7]) if len(sys.argv) > 7 else None
    run(code, p, shots, seed, which, procs, limit)
