"""Pass 3: the guesses of the LAST FEW BP steps of the first attempts.

BP's guess keeps changing from step to step on a hard shot; the final guess is
one snapshot. A decoder could just as well keep the guesses of the last few
steps (it computes them anyway). The repository's BP only returns the final
guess, but BP is deterministic, so the guess after t steps is obtained here by
running again with max_iter = t. (In a real decoder this costs nothing extra;
here it costs extra runs, which are NOT counted as decoder work.)

Done for the first attempt and the first 20 retries, steps 97..100.

    python rescue/votesolve/vs_laststeps.py 108 0.003 40000 1 [procs]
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
N_ATT = 21
STEPS = list(range(97, 100))           # plus the final step (100), already cached


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, bp=P.new_bp())


def job(args):
    gid, cdir = args
    path = os.path.join(cdir, f"last_{gid}.npz")
    if os.path.exists(path):
        return gid, 0.0
    t0 = time.time()
    P, bp = _G["P"], _G["bp"]
    sh = vs_lib.load_shot(cdir, gid)
    s, G = sh["s"], sh["G"]
    A = min(N_ATT, len(G))
    snap = np.zeros((A, len(STEPS) + 1, P.n), np.uint8)
    for a in range(A):
        pos = np.asarray(sh["flips"][a], dtype=np.int64)
        sa = np.remainder(s + P.syndrome_of(pos), 2)
        for k, t in enumerate(STEPS):
            bp.max_iter = t
            out, st, ok = lab.run_bp(bp, sa)
            assert not ok and st == t
            out = out.astype(np.uint8).copy()
            out[pos] = 1 - out[pos]
            snap[a, k] = out
        snap[a, -1] = G[a]
        if a == 0:                      # BP is deterministic: the full run gives the cached guess
            bp.max_iter = P.cfg["max_iter"]
            out, st, ok = lab.run_bp(bp, sa)
            assert np.array_equal(out.astype(np.uint8), G[0])
    bp.max_iter = P.cfg["max_iter"]
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, snap=np.packbits(snap, axis=2, bitorder="little"), n=P.n, steps=np.array(STEPS + [100]))
    os.replace(tmp, path)
    return gid, time.time() - t0


def load_last(cdir, gid):
    z = np.load(os.path.join(cdir, f"last_{gid}.npz"))
    return np.unpackbits(z["snap"], axis=2, bitorder="little")[:, :, :int(z["n"])]   # attempts x steps x faults


def run(code, p, shots, seed, procs=1):
    R = lab.records(code, p, shots=shots, seed=seed)
    cdir = vs_lib.cache_dir(code, p, shots, seed)
    ids = [g for g in vs_lib.no_answer_ids(R) if os.path.exists(os.path.join(cdir, f"shot_{g}.npz"))]
    todo = [(g, cdir) for g in ids if not os.path.exists(os.path.join(cdir, f"last_{g}.npz"))]
    if todo:
        with mp.Pool(procs, initializer=init, initargs=(code, p)) as pool:
            out = pool.map(job, todo, chunksize=1)
        print(f"last steps on {len(out)} shots, {np.mean([o[1] for o in out]):.2f} s per shot", flush=True)
    return ids, cdir


if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    start = time.time()
    ids, cdir = run(code, p, shots, seed, procs)
    print(f"{len(ids)} shots done; wall {time.time() - start:.0f} s")
