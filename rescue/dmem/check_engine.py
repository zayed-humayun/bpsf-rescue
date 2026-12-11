"""Checks of the dmembp engine.
1. no memory: same answers and step counts as the ldpc library's flooding min-sum
2. with memory: same as a slow numpy version written straight from the formulas"""
import sys, time, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'rescue/dmem')
import lab, dmembp
from ldpc import BpDecoder

code, p, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
P = lab.Problem(code, p)
H = P.H; M, N = H.shape
dets, true_class, faults = P.sample(n, 4242)
eng = dmembp.DMem(H, P.priors)
print("matrix", H.shape, "edges", H.nnz)

for alpha in (0.0, 0.9):
    ref = BpDecoder(H, error_channel=list(P.priors), max_iter=100, bp_method="minimum_sum",
                    ms_scaling_factor=alpha, schedule="parallel")
    same = conv = both = stepdiff = 0
    t0 = time.time(); tot = 0
    for s in dets:
        ok, steps, g, out, _ = eng.run(s, 100, alpha=(alpha if alpha > 0 else -1))
        tot += steps
        r = ref.decode(np.asarray(s, dtype=np.uint8))
        conv += ok; both += (ok and ref.converge)
        if ok == bool(ref.converge):
            if ok:
                same += int(np.array_equal(g, r)); stepdiff += int(steps != ref.iter)
            else:
                same += 1
    print(f"alpha={alpha}: mine converged {conv}/{n}; agree with ldpc on {same}/{n} shots "
          f"(step count differs on {stepdiff}); {1e3*(time.time()-t0)/max(tot,1):.3f} ms per step incl. ldpc")

# 2. slow numpy reference with memory
Hc = H.tocoo(); r_, c_ = Hc.row, Hc.col
order = np.lexsort((c_, r_)); r_, c_ = r_[order], c_[order]
llr = np.log((1 - P.priors) / P.priors)
def slow(s, T, gam, init):
    v2c = llr[c_].copy(); out = (llr if init is None else init).copy()
    for t in range(1, T + 1):
        a = 1 - 2.0 ** (-t)
        c2v = np.empty_like(v2c)
        for i in range(M):
            idx = np.flatnonzero(r_ == i); x = v2c[idx]
            for k, e in enumerate(idx):
                o = np.delete(x, k)
                c2v[e] = (-1) ** int(s[i]) * a * np.prod(np.where(o <= 0, -1.0, 1.0)) * np.min(np.abs(o))
        lam = (1 - gam) * llr + gam * out
        out = lam + np.bincount(c_, weights=c2v, minlength=N)
        v2c = out[c_] - c2v
        g = (out <= 0).astype(np.uint8)
        if np.array_equal((H @ g) % 2, s): return True, t, g, out
    return False, T, g, out
rng = np.random.default_rng(5)
bad = 0; done = 0
for s in dets[:3]:
    gam = rng.uniform(-0.24, 0.66, N); init = llr + rng.normal(0, 3, N)
    a = eng.run(s, 6, gamma=gam, init_out=init); b = slow(s, 6, gam, init)
    done += 1
    if not (a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.allclose(a[3], b[3], atol=1e-9)):
        bad += 1
print(f"memory runs: {done - bad}/{done} identical to the slow numpy version")
