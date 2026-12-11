"""Check the verifier's implementation against the developer's saved per-shot
output on a few seed-1 (development) no-answer shots, and check that BP is
deterministic. No truth is used."""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import multiprocessing as mp
import pickle
import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish/verify")
import vcore  # noqa: E402
from vcore import lab  # noqa: E402
from vrun import noans_ids  # noqa: E402

code, p, shots = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
nmain, nctrl = int(sys.argv[4]), int(sys.argv[5])
R = lab.records(code, p, shots=shots, seed=1, verbose=False)
P = lab.Problem(code, p)
ids = noans_ids(R)
dev = {d["gid"]: d for d in pickle.load(open(ROOT + f"/rescue/finish/out/main_{code}_p{p}.pkl", "rb"))}
import glob
devc = {}
for f in glob.glob(ROOT + f"/rescue/finish/out/ctrl_{code}_p{p}.pkl.from*"):
    for d in pickle.load(open(f, "rb")):
        devc[d["gid"]] = d
jobs = [("main", code, p, g, R.syndrome(g, P.m), R.seed_of(g)) for g in ids[:nmain]]
jobs += [(k, code, p, g, R.syndrome(g, P.m), R.seed_of(g)) for g in ids[:nctrl] for k in ("waves", "patience")]
# also: the retries I regenerate must have the same step counts as the record
with mp.Pool(2) as pool:
    res = pool.map(vcore.job, jobs, chunksize=1)
bad = 0
for job, (kind, r) in zip(jobs, res):
    g = job[3]
    if kind == "main":
        d = dev[g]
        rec_steps = [t["steps"] for t in R.hard[g]["trials"]]
        same_steps = list(r["gsteps"][1:]) == rec_steps and list(d["steps"]) == list(r["gsteps"])
        same_unsat = np.array_equal(d["unsat"], r["unsat"])
        diffs = 0
        for (L, Rr) in vcore.CONFIGS:
            for j, row in enumerate(r["cfg"][(L, Rr)]):
                c = d["chains"][L][j]
                dev_ok = c["ok"] and len(c["hist"]) <= Rr
                dev_steps = [h[0] for h in c["hist"][:Rr]]
                if dev_ok != row[0] or dev_steps != list(row[1]):
                    diffs += 1
                elif dev_ok and (c["cls"] != row[2] or abs(c["cost"] - row[3]) > 1e-9):
                    diffs += 1
        na = {cfg: sum(x[0] for x in rows) for cfg, rows in r["cfg"].items()}
        print(f"main shot {g}: retry steps equal to the record and to the developer: {same_steps}; unsat equal: {same_unsat}; "
              f"chains differing from the developer's: {diffs}; finished answers {na}; osd0 {r['osd0']}; wall {r['wall']:.1f}s")
        bad += (not same_steps) + (not same_unsat) + diffs
    elif kind == "waves":
        d = devc.get(g)
        if d is None:
            print("no developer control for", g)
            continue
        for w in (2, 3):
            same = all(a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and (not a[0] or abs(a[3] - b[3]) < 1e-9)
                       for a, b in zip(r["waves"][w], d["waves"][w]))
            print(f"waves shot {g} wave {w}: equal to the developer's: {same}; converged {sum(a[0] for a in r['waves'][w])}")
            bad += not same
        print(f"   wave 4 converged {sum(a[0] for a in r['waves'][4])}; wall {r['wall']:.1f}s")
    else:
        d = devc.get(g)
        if d is None:
            continue
        same = all(a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and (not a[0] or abs(a[3] - b[3]) < 1e-9)
                   for a, b in zip(r["patience"], d["patience"]))
        print(f"patience shot {g}: equal to the developer's: {same}; converged by 400: {sum(a[0] for a in r['patience'])}; wall {r['wall']:.1f}s")
        bad += not same
# determinism of BP: the same syndrome, decoded again after other work, and with another decoder object
v = vcore.get(code, p)
s = R.syndrome(ids[0], P.m)
a = v.first(s)
v.first(R.syndrome(ids[1], P.m))
b = v.first(s)
bp2 = P.new_bp()
o2, t2, ok2 = lab.run_bp(bp2, s)
print("BP deterministic (same object, after another shot):", np.array_equal(a[0], b[0]) and a[1] == b[1],
      "| fresh object:", np.array_equal(a[0], np.array(o2, dtype=np.uint8)))
# max_iter is honoured: a run with limit 400 that has not converged by step 100 ... steps > 100
bp2.max_iter = 37
o3, t3, ok3 = lab.run_bp(bp2, s)
print("max_iter honoured (limit 37 -> steps", t3, ", converged", ok3, ")")
print("PROBLEMS:", bad)
