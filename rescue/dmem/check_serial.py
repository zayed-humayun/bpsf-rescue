"""Checks of the serial-schedule BP in dmembp.

1. fast version == plain port, bit for bit (same seed), with and without shuffling
2. plain port with a fixed order == the repository's decoder with a fixed order
   (random_schedule_seed=-1 switches its shuffling off)
3. with shuffling the repository seeds from the clock, so only statistics can
   be compared: first-attempt failures and steps on recorded shots
usage: python rescue/dmem/check_serial.py CODE P SHOTS SEED N"""
import sys, time, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'rescue/dmem')
import lab, dmembp
from myldpc.bp_decoder import BpDecoder
code, p, shots, seed, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
R = lab.records(code, p, shots=shots, seed=seed, procs=3, verbose=False, lean=True)
P = lab.Problem(code, p)
eng = dmembp.DMem(P.H, P.priors)
N = P.H.shape[1]
print("matrix", P.H.shape, "edges", P.H.nnz, "mean row weight %.1f" % (P.H.nnz / P.H.shape[0]), flush=True)

def same(a, b):
    return a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3]) \
        and (a[4] is None or np.array_equal(a[4], b[4]))

k = min(n, 120); eq = 0
for g in range(k):
    s = R.syndrome(g, P.m)
    eq += same(eng.run_serial(s, 100, 77 + g, count_osc=True), eng.run_serial_ref(s, 100, 77 + g, count_osc=True))
    eq += same(eng.run_serial(s, 100, 0, shuffle=False), eng.run_serial_ref(s, 100, 0, shuffle=False))
print(f"1. fast == plain port (guess, beliefs, steps, oscillation counts): {eq}/{2*k} runs", flush=True)

ref = BpDecoder(P.H, error_channel=P.priors, max_iter=100, bp_method="ms", ms_scaling_factor=0,
                schedule="serial", serial_schedule_order=list(range(N)), random_schedule_seed=-1)
eq = tot = 0; late = []
for g in range(k):
    s = R.syndrome(g, P.m)
    ok, st, gu, out, _ = eng.run_serial(s, 100, 0, shuffle=False)
    o, st2, ok2 = lab.run_bp(ref, s)
    good = (ok == ok2 and st == st2 and (not ok or np.array_equal(gu, np.asarray(o, dtype=np.uint8))))
    eq += good; tot += 1
    if not good: late.append((st, st2))
print(f"2. fixed order: identical to the repository decoder on {eq}/{tot} shots; mismatches (my steps, their steps): {late[:6]}", flush=True)

ok_t = np.asarray(R.ok1[:n], dtype=bool); t_t = np.asarray(R.t1[:n])
ok_m = np.zeros(n, bool); t_m = np.zeros(n, int); wrong = 0
t0 = time.time(); steps = 0
for g in range(n):
    ok, st, gu, out, _ = eng.run_serial(R.syndrome(g, P.m), 100, 1000 + g)
    ok_m[g] = ok; t_m[g] = st; steps += st
    wrong += int(ok and P.cls_of(np.flatnonzero(gu)) != R.true_cls[g])
dt = time.time() - t0
both = ok_t & ok_m
print(f"3. random order, first attempt fails: theirs {int((~ok_t).sum())}/{n}, mine {int((~ok_m).sum())}/{n}, both {int((~ok_t & ~ok_m).sum())}")
print(f"   mean steps when both converge: theirs {t_t[both].mean():.2f}, mine {t_m[both].mean():.2f}; my wrong-class answers {wrong}")
print(f"   speed of the fast version: {1e3*dt/steps:.2f} ms per step")
