"""Timing probe for the reference lane (no results are taken from here)."""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys, time
import numpy as np
sys.path.insert(0, ROOT)
import lab
from ldpc import BpOsdDecoder

code = sys.argv[1]
shots = {"108": 40000, "144": 20000}[code]
P = lab.Problem(code, 0.003)
R = lab.records(code, 0.003, shots=shots, seed=1)
print("m n", P.m, P.n, "nnz", P.H.nnz, "hard", len(R.hard_ids), "mean t1 easy", R.t1[R.ok1].mean())
noans = [g for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
print("no-answer", len(noans), "work", R.work())
dec = BpOsdDecoder(P.H, channel_probs=P.priors, max_iter=1000, bp_method="ms",
                   ms_scaling_factor=0, osd_method="osd_cs", osd_order=10)
print("decoder:", dec.bp_method, dec.ms_scaling_factor, dec.schedule, dec.osd_method, dec.osd_order, dec.max_iter)
print("priors equal:", np.allclose(np.array(dec.error_channel), P.priors))
bp = P.new_bp()
# easy shots
easy = np.flatnonzero(R.ok1)[:300]
t = time.time(); agree = 0
for g in easy:
    s = R.syndrome(g, P.m)
    out = dec.decode(s)
    agree += (dec.iter == R.t1[g]) or not s.any()
print("easy: %.2f ms/shot, same step count as repo BP in %d of %d" % (1000 * (time.time() - t) / len(easy), agree, len(easy)))
# hard shots
hard = R.hard_ids[:40]
t = time.time(); its = []; conv = 0
for g in hard:
    s = R.syndrome(g, P.m)
    out = dec.decode(s)
    its.append(dec.iter); conv += bool(dec.converge)
    assert np.array_equal(P.syndrome_of(np.flatnonzero(out)), s)
el = time.time() - t
print("hard: %.1f ms/shot; BP converged within 1000 in %d of %d; iters" % (1000 * el / len(hard), conv, len(hard)), sorted(its))
# no-answer shots
t = time.time(); its = []; conv = 0; right = 0
for g in noans[:10]:
    s = R.syndrome(g, P.m)
    out = dec.decode(s)
    its.append(dec.iter); conv += bool(dec.converge)
    right += P.cls_of(np.flatnonzero(out)) == R.true_cls[g]
el = time.time() - t
print("no-answer: %.1f ms/shot; BP converged in %d of 10; right %d; iters" % (1000 * el / 10, conv, right), its)
# repo BP speed
t = time.time()
for g in noans[:10]:
    lab.run_bp(bp, R.syndrome(g, P.m))
print("repo BP 100 steps: %.1f ms" % (1000 * (time.time() - t) / 10))
