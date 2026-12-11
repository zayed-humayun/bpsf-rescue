"""Pass 2: FINISH (the scout's residual decoding) on every failed guess.

FINISH keeps a failed guess g, computes the leftover syndrome r = s xor H g and
runs ordinary BP on r; if that converges to x, the answer is g xor x; otherwise
it repeats from the new guess, up to 3 rounds. This pass runs it on all the
failed guesses of a no-answer shot and stores every answer, with the round at
which it was found and the BP steps of every round, so that "1 round" and
"3 rounds", "all guesses" and "best 20 guesses" can all be read off later.

finish_trace() below is the scout's finish() (rescue/scouts/residual_scout.py) with
the steps of each round kept; the two are checked against each other on the
first three guesses of every shot.

The worker gets only (shot id, cache path): the truth never enters.

    python rescue/votesolve/vs_finish.py 108 0.003 40000 1 [procs]
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/scouts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402
from residual_scout import finish as scout_finish  # noqa: E402

_G = {}
DEPTH = 3


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, bpr=P.new_bp())


def finish_trace(P, bpr, s, guess, depth=DEPTH):
    """Returns (answer indices or None, [BP steps of each round that ran])."""
    g = guess.copy()
    steps = []
    for _ in range(depth):
        r = (s ^ P.syndrome_of(np.flatnonzero(g))).astype(np.uint8)
        out, st, ok = lab.run_bp(bpr, r)
        steps.append(st)
        g = g ^ out.astype(np.uint8)
        if ok:
            return np.flatnonzero(g), steps
    return None, steps


def job(args):
    gid, cdir = args
    path = os.path.join(cdir, f"finish_{gid}.npz")
    if os.path.exists(path):
        return gid, 0.0
    t0 = time.time()
    P, bpr = _G["P"], _G["bpr"]
    sh = vs_lib.load_shot(cdir, gid)
    s, G = sh["s"], sh["G"]
    A = len(G)
    rnd = np.zeros(A, np.int32)                 # round at which the guess was finished, 0 = never
    steps = np.zeros((A, DEPTH), np.int32)      # BP steps of each round that ran
    cost = np.full(A, np.inf)
    cls = np.full(A, -1, np.int64)
    sols = []
    for a in range(A):
        ans, st = finish_trace(P, bpr, s, G[a])
        steps[a, :len(st)] = st
        if a < 3:                               # same as the scout's function?
            ref, ref_steps, ref_runs = scout_finish(P, bpr, s, G[a], DEPTH)
            assert (ans is None) == (ref is None) and ref_steps == sum(st) and ref_runs == len(st)
            assert ans is None or np.array_equal(ans, ref)
        if ans is None:
            sols.append(np.zeros(0, np.int64))
            continue
        assert np.array_equal(P.syndrome_of(ans), s)
        rnd[a], cost[a], cls[a] = len(st), P.cost_of(ans), P.cls_of(ans)
        sols.append(ans.astype(np.int64))
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, rnd=rnd, steps=steps, cost=cost, cls=cls,
             sol_idx=np.concatenate(sols), sol_ptr=np.cumsum([0] + [len(x) for x in sols]))
    os.replace(tmp, path)
    return gid, time.time() - t0


def load_finish(cdir, gid):
    z = np.load(os.path.join(cdir, f"finish_{gid}.npz"))
    ptr = z["sol_ptr"]
    sols = [z["sol_idx"][ptr[a]:ptr[a + 1]] for a in range(len(ptr) - 1)]
    return dict(rnd=z["rnd"], steps=z["steps"], cost=z["cost"], cls=z["cls"], sols=sols)


def run(code, p, shots, seed, procs=1):
    R = lab.records(code, p, shots=shots, seed=seed)
    cdir = vs_lib.cache_dir(code, p, shots, seed)
    ids = [g for g in vs_lib.no_answer_ids(R) if os.path.exists(os.path.join(cdir, f"shot_{g}.npz"))]
    todo = [(g, cdir) for g in ids if not os.path.exists(os.path.join(cdir, f"finish_{g}.npz"))]
    if todo:
        with mp.Pool(procs, initializer=init, initargs=(code, p)) as pool:
            out = pool.map(job, todo, chunksize=1)
        print(f"FINISH on {len(out)} shots, {np.mean([o[1] for o in out]):.2f} s per shot", flush=True)
    return ids, cdir


if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    start = time.time()
    ids, cdir = run(code, p, shots, seed, procs)
    print(f"{len(ids)} shots done; wall {time.time() - start:.0f} s")
