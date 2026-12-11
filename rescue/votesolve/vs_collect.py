"""Pass 1: regenerate the failed attempts of every no-answer shot and cache them.

For each shot where ordinary BP-SF has no answer, redo the first BP attempt and
all the retries exactly as BP-SF did them (lab.trial_sets reproduces the same
flip sets), and keep each attempt's final guess and final beliefs.

The worker gets only (shot id, syndrome, seed): the truth never enters.

    python rescue/votesolve/vs_collect.py 108 0.003 40000 1 [procs]
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402

_G = {}


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, bp=P.new_bp(), bpt=P.new_bp())


def job(args):
    gid, s, seed, path = args
    if os.path.exists(path):
        return gid, 0.0, 0
    t0 = time.time()
    P, bp, bpt = _G["P"], _G["bp"], _G["bpt"]
    out1, t1, ok1 = lab.run_bp(bp, s)
    assert not ok1
    osc = np.array(bp.oscillation_counts)
    llr1 = np.array(bp.log_prob_ratios, dtype=np.float64)
    cands, sets = lab.trial_sets(P, osc, seed)
    A = 1 + len(sets)
    G = np.zeros((A, P.n), np.uint8)
    L = np.zeros((A, P.n), np.float32)
    steps = np.zeros(A, np.int32)
    G[0], L[0], steps[0] = out1, llr1, t1
    for k, pos in enumerate(sets):
        pos = np.asarray(pos, dtype=np.int64)
        out, st, ok = lab.run_bp(bpt, np.remainder(s + P.syndrome_of(pos), 2))
        assert not ok, "a retry converged: this is not a no-answer shot"
        out = out.astype(np.uint8).copy()
        out[pos] = 1 - out[pos]
        G[k + 1], L[k + 1], steps[k + 1] = out, np.array(bpt.log_prob_ratios), st
    flip_idx = np.array([x for pos in sets for x in pos], dtype=np.int64)
    flip_ptr = np.cumsum([0, 0] + [len(pos) for pos in sets])
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, n=P.n, s=s.astype(np.uint8), Gp=np.packbits(G, axis=1, bitorder="little"),
             L=L, llr1=llr1, osc1=osc.astype(np.int32), steps=steps,
             flip_idx=flip_idx, flip_ptr=flip_ptr)
    os.replace(tmp, path)
    return gid, time.time() - t0, int(steps.sum())


def collect(code, p, shots, seed, procs=2, limit=None):
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    cdir = vs_lib.cache_dir(code, p, shots, seed)
    ids = vs_lib.no_answer_ids(R)
    if limit:
        ids = ids[:limit]
    jobs = [(g, R.syndrome(g, P.m), R.seed_of(g), os.path.join(cdir, f"shot_{g}.npz")) for g in ids]
    todo = [j for j in jobs if not os.path.exists(j[3])]
    if todo:
        with mp.Pool(procs, initializer=init, initargs=(code, p)) as pool:
            out = pool.map(job, todo, chunksize=1)
        tt = [o[1] for o in out if o[1] > 0]
        print(f"regenerated {len(tt)} shots, {np.mean(tt):.2f} s per shot, "
              f"{np.mean([o[2] for o in out if o[1] > 0]):.0f} BP steps per shot", flush=True)
    return ids, cdir


if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    start = time.time()
    ids, cdir = collect(code, p, shots, seed, procs, limit)
    print(f"{len(ids)} no-answer shots cached in {cdir}; wall {time.time() - start:.0f} s")
