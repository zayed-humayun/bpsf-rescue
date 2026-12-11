"""Verifier's heavy lifting. Never reads the truth.

    python vrun.py KIND:CODE:P:SHOTS:SEED[:MAXGID[:MAXN]] ...

KIND = main | waves | patience. Only no-answer shots (known to the decoder) are
processed, in shot order; MAXGID keeps shots with id < MAXGID, MAXN keeps the
first MAXN of them. Results are appended one by one to
out/KIND_CODE_pP_sSEED.pkls (a stream of pickles), so partial output is usable.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import multiprocessing as mp
import os
import pickle
import sys
import time

sys.path.insert(0, ROOT + "/rescue/finish/verify")
import vcore  # noqa: E402
from vcore import lab  # noqa: E402

OUT = ROOT + "/rescue/finish/verify/out"


def path_of(kind, code, p, seed):
    return f"{OUT}/{kind}_{code}_p{p}_s{seed}.pkls"


def read_stream(path):
    res = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            while True:
                try:
                    res.append(pickle.load(f))
                except EOFError:
                    break
    return res


def noans_ids(R):
    return [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[int(g)]["trials"])]


if __name__ == "__main__":
    start = time.time()
    jobs, dest = [], {}
    for spec in sys.argv[1:]:
        f = spec.split(":")
        kind, code, p, shots, seed = f[0], f[1], float(f[2]), int(f[3]), int(f[4])
        maxgid = int(f[5]) if len(f) > 5 and f[5] else None
        maxn = int(f[6]) if len(f) > 6 and f[6] else None
        R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
        P = vcore.get(code, p).P
        ids = noans_ids(R)
        if maxgid is not None:
            ids = [g for g in ids if g < maxgid]
        if maxn is not None:
            ids = ids[:maxn]
        path = path_of(kind, code, p, seed)
        done = {r["gid"] for r in read_stream(path)}
        ids = [g for g in ids if g not in done]
        for g in ids:
            jobs.append((kind, code, p, g, R.syndrome(g, P.m), R.seed_of(g)))
            dest[(kind, code, p, g)] = path
        print(f"{spec}: {len(ids)} shots to do ({len(done)} already done)", flush=True)
        del R
    with mp.Pool(2) as pool:
        for k, (job, (kind, res)) in enumerate(zip(jobs, pool.imap(vcore.job, jobs, chunksize=1))):
            with open(dest[(job[0], job[1], job[2], job[3])], "ab") as f:
                pickle.dump(res, f, protocol=4)
            if (k + 1) % 10 == 0:
                print(f"{k + 1}/{len(jobs)} jobs, {time.time() - start:.0f} s (last: {job[0]} {job[1]} p={job[2]})", flush=True)
    print(f"ALL DONE {len(jobs)} jobs in {time.time() - start:.0f} s", flush=True)
