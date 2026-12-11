"""Reference bar: BP-OSD exactly as the authors ran it as their baseline
(test.py: ldpc.BpOsdDecoder, min-sum BP, ms_scaling_factor=0, OSD method
'osd_cs', order 10), on the SAME syndromes as a cached lab record set.

    python rescue/reference/bposd.py CODE MAX_ITER PART NPARTS [all|hard|noans] [LIMIT]

  CODE      108 or 144 (p = 0.003, seed 1, the cached development sets;
            another record set: see refcfg.py)
  MAX_ITER  BP step limit (the authors used 1000; 100 = same limit as BP-SF)
  PART/NPARTS  process shots PART, PART+NPARTS, ... (to split the work)
  all|hard  'all' decodes every shot.  'hard' decodes only shots whose first
            BP attempt did not converge in 100 steps (only valid for MAX_ITER
            = 100: on the other shots BP converges, OSD is never called and the
            answer is the recorded first attempt; the 'all' run at 1000 steps
            checks that the ldpc package's BP reproduces the repository's BP).
            'noans' decodes only the no-answer shots of BP-SF (first attempt and
            all 100 retries failed), for the hybrid "BP-SF, then OSD".
  LIMIT     only the first LIMIT shots of the part (for a sample run)

One decode call gives two decoders: the OSD-order-10 answer (what the authors
used) and the OSD-0 answer (ldpc keeps it in dec.osd0_decoding).
The truth (R.true_cls) is used only for the fail flags written at the end.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/reference")
import lab  # noqa: E402
import refcfg  # noqa: E402
from ldpc import BpOsdDecoder  # noqa: E402



def main():
    code, max_iter, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else "all"
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    assert mode in ("all", "hard", "noans") and (mode != "hard" or max_iter == 100)
    p, shots, seed, OUT = refcfg.cfg(code)     # default: p = 0.003, seed 1 (see refcfg.py)
    P = lab.Problem(code, p)
    R = lab.records(code, p, shots=shots, seed=seed)
    dec = BpOsdDecoder(P.H, channel_probs=P.priors, max_iter=max_iter, bp_method="ms",
                       ms_scaling_factor=0, osd_method="osd_cs", osd_order=10)
    assert np.allclose(np.array(dec.error_channel), P.priors)
    noans = np.array([g for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])])
    ids = {"all": np.arange(R.shots), "hard": R.hard_ids, "noans": noans}[mode][part::nparts][:limit]
    n = len(ids)
    iters = np.zeros(n, np.int32)
    conv = np.zeros(n, bool)
    cls_w, cls_0 = np.zeros(n, np.int64), np.zeros(n, np.int64)
    cost_w, cost_0 = np.zeros(n), np.zeros(n)
    same1 = np.zeros(n, bool)        # easy shots: identical to the recorded first attempt?
    wall = np.zeros(n)
    start = time.time()
    for k, g in enumerate(ids):
        s = R.syndrome(g, P.m)
        t = time.time()
        if not s.any():              # nothing to decode
            idx_w = idx_0 = np.zeros(0, np.int64)
            iters[k], conv[k] = 0, True
        else:
            out = np.asarray(dec.decode(s))
            iters[k], conv[k] = dec.iter, bool(dec.converge)
            idx_w = np.flatnonzero(out)
            idx_0 = idx_w if conv[k] else np.flatnonzero(np.asarray(dec.osd0_decoding))
        wall[k] = time.time() - t
        for idx in (idx_w, idx_0):   # every answer must explain its syndrome
            assert np.array_equal(P.syndrome_of(idx), s), g
        cls_w[k], cost_w[k] = P.cls_of(idx_w), P.cost_of(idx_w)
        cls_0[k], cost_0[k] = P.cls_of(idx_0), P.cost_of(idx_0)
        if R.ok1[g]:
            same1[k] = np.array_equal(idx_w, np.sort(R.sol1[g]))
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1}/{n}  {time.time() - start:.0f} s", flush=True)
    true = R.true_cls[ids]           # scoring only
    tag = f"bposd_{code}_i{max_iter}_{mode}_{part}of{nparts}" + ("_sample" if limit else "")
    np.savez_compressed(f"{OUT}/{tag}.npz", ids=ids, iters=iters, conv=conv, cls_w=cls_w, cls_0=cls_0,
                        cost_w=cost_w, cost_0=cost_0, same1=same1, wall=wall,
                        fail_w=cls_w != true, fail_0=cls_0 != true)
    print(f"{tag}: {n} shots in {time.time() - start:.0f} s | BP converged {int(conv.sum())} | "
          f"OSD called {int((~conv).sum())} | failures OSD-10 {int((cls_w != true).sum())}, "
          f"OSD-0 {int((cls_0 != true).sum())} | mean BP steps {iters.mean():.1f} | "
          f"easy shots identical to recorded first attempt {int(same1.sum())} of {int(R.ok1[ids].sum())}",
          flush=True)


if __name__ == "__main__":
    main()
