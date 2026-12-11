"""Control: hand the no-answer shots to the 'ldpc' package's BP-OSD.

This is the authors' BP-OSD baseline (test.py: min-sum BP, osd_cs, order 10,
1000 BP steps) used as a fallback for the shots where BP-SF has no answer, and
the same with 100 BP steps (so that its BP run is BP-SF's first attempt) and
with OSD-0. It checks that the gain of the vote-ordered solve does not simply
come from "doing an OSD at all".

    python rescue/votesolve/vs_control_bposd.py 108 0.003 40000 1

The decoding loop sees syndromes only; the truth is used afterwards to score.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_lib  # noqa: E402

CONFIGS = [("BP 100 steps + OSD-0", 100, "osd_0", 0),
           ("BP 100 steps + OSD-CS 10", 100, "osd_cs", 10),
           ("BP 1000 steps + OSD-CS 10 (the authors' BP-OSD setting)", 1000, "osd_cs", 10)]

if __name__ == "__main__":
    from ldpc import BpOsdDecoder
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    ids = vs_lib.no_answer_ids(R)
    syn = {g: R.syndrome(g, P.m) for g in ids}
    answers = {}
    for name, it, method, order in CONFIGS:
        dec = BpOsdDecoder(P.H, channel_probs=P.priors, max_iter=it, bp_method="ms",
                           ms_scaling_factor=0, osd_method=method, osd_order=order)
        t0 = time.time()
        ans = {}
        for g in ids:
            out = np.asarray(dec.decode(syn[g]))
            idx = np.flatnonzero(out)
            assert np.array_equal(P.syndrome_of(idx), syn[g])
            ans[g] = (P.cls_of(idx), P.cost_of(idx))
        answers[name] = (ans, 1000 * (time.time() - t0) / len(ids))
    import pickle
    with open(os.path.join(vs_lib.HERE, f"control_bposd_{code}_p{p}_n{shots}_s{seed}.pkl"), "wb") as f:
        pickle.dump(answers, f)
    # ---- scoring ----
    base = int(R.fail_serial.sum())
    print(f"code {code}, p={p}, {shots:,} shots (seed {seed}): BP-SF fails {base} times; no-answer shots {len(ids)}")
    flags = {}
    for name, (ans, ms) in answers.items():
        fs = R.fail_serial.copy()
        for g in ids:
            fs[g] = ans[g][0] != int(R.true_cls[g])
        flags[name] = fs
        right = sum(not fs[g] for g in ids)
        print(f"  right {right:>4} of {len(ids)}   {ms:6.0f} ms per shot   ", end="")
        lab.compare(fs, R.fail_serial, P.d, label="BP-SF, then " + name, base_label="BP-SF")
    # head to head with the vote-ordered solve, if votesolve.py has been run on this record set
    dp = os.path.join(vs_lib.HERE, f"decoders_{code}_p{p}_n{shots}_s{seed}.pkl")
    if os.path.exists(dp):
        with open(dp, "rb") as f:
            dec = pickle.load(f)
        for mine in ("vote-ordered solve + all singles", "(ii) cheapest of FINISH 3r and vote solve + all singles"):
            fv = R.fail_serial.copy()
            for g in ids:
                a = dec[g][mine]["ans"]
                fv[g] = a is None or a["cls"] != int(R.true_cls[g])
            print(f"head to head, BP-SF then '{mine}' against BP-SF then ...")
            for name in flags:
                lab.compare(fv, flags[name], P.d, label="   ... " + name[:40], base_label="it")
