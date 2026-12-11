"""Score the cached verifier passes. The truth is used here and only here.

    python rescue/votesolve/verify/vv_score.py CODE P SHOTS SEED
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import glob
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
import lab  # noqa: E402

IDEA = "vote + all singles"
A_NAMES = [IDEA, "vote plain", "vote (first 20 retries) + all singles",
           "OSD-0, first attempt's beliefs", "OSD + all singles, first attempt's beliefs"]


def load(od, which):
    out = {}
    for f in glob.glob(os.path.join(od, f"{which}_*.pkl")):
        with open(f, "rb") as fh:
            out[int(os.path.basename(f)[2:-4])] = pickle.load(fh)
    return out


def main(code, p, shots, seed):
    R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
    P = lab.Problem(code, p)
    od = os.path.join(HERE, "out", f"{code}_p{p}_n{shots}_s{seed}")
    ids = [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
    A, B = load(od, "A"), load(od, "B")
    base = R.fail_serial
    print(f"\n=== {code} p={p}, {shots:,} shots, seed {seed}{' (LEAN record: fail_mincost not available)' if R.lean else ''} ===")
    print(f"repository BP-SF: {int(base.sum())} failures; hard shots {len(R.hard_ids)}; no-answer shots {len(ids)} "
          f"({100 * len(ids) / shots:.3f}% of shots); pass A done on {len(A)}, pass B on {len(B)}")
    assert all(base[g] for g in ids)
    if not A:
        return
    done = [g for g in ids if g in A]
    if len(done) < len(ids):
        print(f"WARNING: pass A covers only {len(done)} of {len(ids)} no-answer shots; the rest stay failures")
    print(f"checks: flip sets regenerated identically on {sum(A[g]['same_sets'] for g in done)}/{len(done)}; "
          f"retries that converged on regeneration: {sum(A[g]['n_conv'] for g in done)}; developer's solver gives the "
          f"same answer on {sum(A[g]['dev_same_answer'] for g in done)}/{len(done)} "
          f"(same class {sum(A[g]['dev_same_class'] for g in done)})")
    true = R.true_cls

    def flag(get, touched):
        f = base.copy()
        for g in touched:
            a = get(g)
            f[g] = a is None or a["cls"] != int(true[g])
        return f

    flags = {}
    print("\nWHOLE DECODER, repository rule on untouched shots; no-answer shots handled by:")
    for nm in A_NAMES:
        f = flag(lambda g: A[g][nm], done)
        flags[nm] = f
        right = sum(not f[g] for g in done)
        print(f"  right {right:>4}/{len(done):<4}", end=" ")
        lab.compare(f, base, P.d, label=nm, base_label="repo BP-SF")
    if not R.lean:
        fm = R.fail_mincost.copy()
        for g in done:
            fm[g] = flags[IDEA][g]
        print("  lowest-cost rule on untouched shots:")
        print("                 ", end=" ")
        lab.compare(fm, base, P.d, label=IDEA + " [lowcost elsewhere]", base_label="repo BP-SF")
        print("                 ", end=" ")
        lab.compare(fm, R.fail_mincost, P.d, label=IDEA + " [lowcost elsewhere]", base_label="lowcost BP-SF")
    print("  head to head (same shots):")
    for nm in A_NAMES[1:]:
        print("                 ", end=" ")
        lab.compare(flags[IDEA], flags[nm], P.d, label="idea vs " + nm, base_label="it")
    wrong = [g for g in done if flags[IDEA][g]]
    cheaper = sum(A[g][IDEA]["cost"] < R.true_cost[g] - 1e-6 for g in wrong)
    print(f"  idea's wrong answers: {len(wrong)}; of these {cheaper} cost LESS than the true faults (analysis only)")
    lk = np.array([A[g]["looked"] for g in done])
    ts = np.array([A[g]["t_solve"] for g in done])
    tb = np.array([A[g]["t_bp"] for g in done])
    st = np.array([A[g]["bp_steps"] for g in done])
    print(f"  solve: matrix {P.m} x {P.n}; columns looked at median {np.median(lk):.0f} (min {lk.min()}, max {lk.max()}); "
          f"candidates {A[done[0]]['n_candidates']}; my solve+search median {1000 * np.median(ts):.0f} ms; "
          f"BP in the same process {1000 * np.median(tb / st):.3f} ms per step -> solve = {np.median(ts) / np.median(tb / st):.0f} BP steps")
    print(f"  faults with a vote: median {np.median([A[g]['n_voted'] for g in done]):.0f}; switched column position: "
          f"median {np.median([A[g]['switched'] for g in done if A[g]['switched'] >= 0] or [-1]):.0f}, "
          f"plain answer kept on {sum(A[g]['switched'] < 0 for g in done)} shots")

    if B:
        sub = [g for g in done if g in B]
        n = len(sub)
        print(f"\nCONTROLS on the first {n} no-answer shots (only these {n} are touched in BOTH columns):")
        fi = flag(lambda g: A[g][IDEA], sub)
        f0 = flag(lambda g: A[g]["OSD-0, first attempt's beliefs"], sub)
        print(f"  idea: right {sum(not fi[g] for g in sub)}/{n}   OSD-0 (c): right {sum(not f0[g] for g in sub)}/{n}")
        ctl = [("a1 patience: first attempt to 1000 steps", lambda g: B[g]["a1"]["ans"], "a1"),
               ("a2 patience: all 101 runs to 200 steps, lowest cost", lambda g: B[g]["a2"]["ans"], "a2"),
               ("a2 same, first converged in list order", lambda g: B[g]["a2"]["first"], "a2"),
               ("b second wave of 100 retries, lowest cost", lambda g: B[g]["b"]["ans"], "b"),
               ("b same, first converged in list order", lambda g: B[g]["b"]["first"], "b"),
               ("authors' BP-OSD (ldpc, 1000 steps + OSD-CS 10)", lambda g: B[g]["osd"]["ans"], "osd"),
               ("(c) OSD-0, first attempt's beliefs", lambda g: A[g]["OSD-0, first attempt's beliefs"], None),
               ("OSD + all singles, first attempt's beliefs", lambda g: A[g]["OSD + all singles, first attempt's beliefs"], None)]
        for nm, get, key in ctl:
            f = flag(get, sub)
            answered = sum(get(g) is not None for g in sub)
            right = sum(not f[g] for g in sub)
            steps = np.mean([B[g][key].get("steps", 0) for g in sub]) if key and key != "osd" else 0
            wait = np.mean([B[g][key].get("wait", 0) for g in sub]) if key and key != "osd" else 0
            print(f"  {nm:<52} answered {answered:>3}, right {right:>3}/{n}; extra BP steps per touched shot "
                  f"{steps:>7.0f} (per shot over all shots {steps * n / shots:.2f}), wait {wait:.0f}")
            print("       whole decoder: ", end="")
            lab.compare(f, base, P.d, label="control", base_label="repo BP-SF")
            print("       head to head:  ", end="")
            lab.compare(fi, f, P.d, label="idea", base_label="this control")
        print(f"  ldpc BP-OSD time per shot: {np.median([B[g]['osd']['ms'] for g in sub]):.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
