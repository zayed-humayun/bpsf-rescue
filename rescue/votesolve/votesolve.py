"""BP-SF with a vote-ordered solve for the shots where BP-SF has no answer.

    cd <repository root>
    export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs
    python rescue/votesolve/votesolve.py 108 0.003 40000 1 [procs] [nofinish]

The four arguments name the record set (lab.records(code, p, shots=, seed=)).
'nofinish' skips the FINISH pass and its rows (FINISH is the slow part: about
300 BP runs per no-answer shot); the solve rows do not need it.

The decoder (only shots where the first attempt AND every retry failed are
touched; everything else is ordinary BP-SF):
  1. keep the final guess of every failed attempt (first attempt + retries)
  2. votes[j] = number of failed guesses that contain fault j
  3. order the faults by votes (most first; ties by the first attempt's
     beliefs, most-likely-fault first)
  4. solve the check equations with the first independent columns in that
     order (Gaussian elimination over GF(2); what BP-OSD calls OSD-0)
  5. "all singles": for every column that was not chosen, switch it on and
     read off the cost of the resulting answer from the reduced matrix; return
     the cheapest of all these answers (cost = sum of ln((1-p)/p) of its faults)
Variants scored below: with / without step 5, with BP-OSD's order instead of
votes (control), FINISH (the scout's residual BP, see vs_finish.py) alone and
combined with the solve.

What is computed where: decode_shot() sees the syndrome, the cached BP outputs
and the matrices only. The truth (R.true_cls) is used in main() for scoring.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
import vs_collect  # noqa: E402
import vs_finish  # noqa: E402
import vs_lib  # noqa: E402
from vs_lib import order_by  # noqa: E402

_G = {}
ALL = dict(lam1=-1)                       # the all-singles search
CS10 = dict(lam1=-1, lam2=10)             # BP-OSD's combination sweep, order 10
BEST = "vote-ordered solve + all singles"


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, S=vs_lib.Solver(P))


def pick_finish(fin, depth, keep=None, unsat=None):
    """FINISH's answer: the cheapest answer found within 'depth' rounds, over
    all failed guesses (or only the 'keep' guesses with fewest unsatisfied
    checks, ties included, as in the scout). Returns (answer or None, work)."""
    A = len(fin["rnd"])
    use = np.ones(A, bool)
    if keep is not None and keep < A:
        use = unsat <= np.sort(unsat, kind="stable")[keep - 1]
    done = (fin["rnd"] > 0) & (fin["rnd"] <= depth) & use
    ran = np.minimum(np.where(fin["rnd"] > 0, fin["rnd"], vs_finish.DEPTH), depth)   # rounds run per guess
    st = fin["steps"][:, :depth] * (np.arange(depth)[None, :] < ran[:, None]) * use[:, None]
    work = dict(runs=int(ran[use].sum()), steps=int(st.sum()), wait=int(st.max(axis=0).sum()))
    if not done.any():
        return None, work
    a = int(np.flatnonzero(done)[np.argmin(fin["cost"][done])])
    return dict(sol=fin["sols"][a], cost=float(fin["cost"][a]), cls=int(fin["cls"][a])), work


def cheaper(a, b):
    """Lowest cost of two answers (either may be None)."""
    if a is None:
        return b
    if b is None:
        return a
    return a if a["cost"] <= b["cost"] else b


def decode_shot(P, S, sh, fin):
    """All decoders' answers for one no-answer shot. No truth in here.
    Returns {decoder: dict(sol, cost, cls, runs, steps, wait, solves, looked)}; an answer of
    None means the decoder has no answer. runs/steps/wait = extra BP work, solves = linear solves."""
    s, G, llr1 = sh["s"], sh["G"], sh["llr1"]
    A = len(G)
    votes = G.sum(axis=0).astype(np.int64)
    unsat = vs_lib.unsat_counts(P, sh)
    zero = dict(runs=0, steps=0, wait=0)
    out = {}

    def put(name, ans, work, solves):
        if ans is not None:
            assert np.array_equal(P.syndrome_of(ans["sol"]), s)
        out[name] = dict(ans=None if ans is None else dict(cost=ans["cost"], cls=ans["cls"]),
                         solves=solves, looked=(ans or {}).get("looked", 0), **work)

    t0 = time.time()
    o_votes = order_by(votes, llr1)
    vs_plain = S.solve(s, o_votes)
    t1 = time.time()
    vs_all = S.solve(s, o_votes, **ALL)
    t2 = time.time()
    o_bp = np.argsort(llr1, kind="stable")
    osd0 = S.solve(s, o_bp)
    osd_all = S.solve(s, o_bp, **ALL)
    osd_cs = S.solve(s, o_bp, **CS10)
    vs20 = S.solve(s, order_by(G[:min(21, A)].sum(axis=0), llr1), **ALL)
    put("control: OSD-0, first attempt's beliefs", osd0, zero, 1)
    put("control: OSD + all singles, first attempt's beliefs", osd_all, zero, 1)
    put("control: OSD-CS 10, first attempt's beliefs", osd_cs, zero, 1)
    put("vote-ordered solve, plain", vs_plain, zero, 1)
    put("vote-ordered solve + all singles", vs_all, zero, 1)
    put("vote-ordered solve + all singles, first 20 retries only", vs20, zero, 1)

    for depth in (1, 3) if fin is not None else ():
        f, w = pick_finish(fin, depth)
        put(f"FINISH {depth} round(s), all failed guesses", f, w, 0)
        if depth == 3:
            f20, w20 = pick_finish(fin, depth, 20, unsat)
            put("FINISH 3 round(s), 20 best failed guesses", f20, w20, 0)
        for nm, v in (("plain", vs_plain), ("+ all singles", vs_all)):
            put(f"(i) FINISH {depth}r, vote solve {nm} only if FINISH has no answer",
                f if f is not None else v, w, 0 if f is not None else 1)
            put(f"(ii) cheapest of FINISH {depth}r and vote solve {nm}", cheaper(f, v), w, 1)
    out["_ms"] = (1000 * (t1 - t0), 1000 * (t2 - t1))
    out["_looked"] = vs_plain["looked"]
    return out


def job(args):
    gid, cdir, with_finish = args
    fin = vs_finish.load_finish(cdir, gid) if with_finish else None
    return gid, decode_shot(_G["P"], _G["S"], vs_lib.load_shot(cdir, gid), fin)


def main(code, p, shots, seed, procs=2, with_finish=True):
    start = time.time()
    ids, cdir = vs_collect.collect(code, p, shots, seed, procs)      # pass 1 (cached)
    if with_finish:
        vs_finish.run(code, p, shots, seed, procs)                    # pass 2 (cached)
    with mp.Pool(procs, initializer=init, initargs=(code, p)) as pool:
        res = dict(pool.map(job, [(g, cdir, with_finish) for g in ids], chunksize=2))
    tag = "" if with_finish else "_nofinish"
    with open(os.path.join(vs_lib.HERE, f"decoders_{code}_p{p}_n{shots}_s{seed}{tag}.pkl"), "wb") as f:
        pickle.dump(res, f)

    # ------------------- scoring: the truth is used from here on -------------------
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    N = len(ids)
    bw = R.work()
    print(f"\ncode {code}, p={p}, {shots:,} shots, seed {seed}. Ordinary BP-SF: {int(R.fail_serial.sum())} failures "
          f"(repository rule), {int(R.fail_mincost.sum())} (lowest-cost rule), {int(R.fail_oracle.sum())} (perfect picker).")
    print(f"No-answer shots (the only shots touched): {N} = {100 * N / shots:.3f}% of all shots. "
          f"BP-SF's own work per shot: {bw['runs']:.2f} BP runs, {bw['steps']:.0f} BP steps.")
    print("Each line: the no-answer shots are handled by the named method. 'elsewhere' = picking rule on the shots")
    print("that are not touched (repo = first converged retry, the repository's rule; lowcost = lowest-cost retry).\n")
    names = [k for k in res[ids[0]] if not k.startswith("_")]
    rows, flags = [], {}
    hdr = (f"{'no-answer shots handled by':<66}{'answ':>5}{'right':>6} |{'fail':>5}{'vs repo BP-SF':>22} |"
           f"{'fail':>5}{'vs repo BP-SF':>22}{'vs lowcost BP-SF':>22}")
    print(f"{'':<66}{'':>11} |{'elsewhere: repo':>27} |{'elsewhere: lowcost':>49}")
    print(hdr)
    for nm in names:
        answered = sum(res[g][nm]["ans"] is not None for g in ids)
        fs, fm = R.fail_serial.copy(), R.fail_mincost.copy()
        for g in ids:
            a = res[g][nm]["ans"]
            bad = a is None or a["cls"] != int(R.true_cls[g])
            fs[g] = fm[g] = bad
        right = sum((not fs[g]) for g in ids)
        flags[nm] = fs
        c1 = lab.compare(fs, R.fail_serial, P.d, quiet=True)
        c2 = lab.compare(fm, R.fail_serial, P.d, quiet=True)
        c3 = lab.compare(fm, R.fail_mincost, P.d, quiet=True)
        runs = sum(res[g][nm]["runs"] for g in ids)
        steps = sum(res[g][nm]["steps"] for g in ids)
        solves = sum(res[g][nm]["solves"] for g in ids)
        wait = [res[g][nm]["wait"] for g in ids]
        rows.append(dict(name=nm, answered=answered, right=right, c1=c1, c2=c2, c3=c3, runs=runs, steps=steps,
                         solves=solves, wait_mean=float(np.mean(wait)), wait_max=int(np.max(wait))))
        fmt = lambda c: f"{100 * c['change']:+5.0f}% f{c['fixed']} b{c['broken']} p={c['p_value']:.1e}"
        print(f"{nm:<66}{answered:>5}{right:>6} |{c1['new']:>5}{fmt(c1):>22} |{c2['new']:>5}{fmt(c2):>22}{fmt(c3):>22}")
    print("\n(f = shots fixed, b = shots broken, p = exact paired p-value, all against the named baseline on the same shots)")

    print(f"\nHEAD TO HEAD on the same shots (repository rule elsewhere): '{BEST}' against each other method")
    for nm in names:
        if nm != BEST:
            lab.compare(flags[BEST], flags[nm], P.d, label="  vs " + nm[:60], base_label="it")

    print(f"\nEXTRA WORK (on top of BP-SF's {bw['runs']:.2f} runs / {bw['steps']:.0f} steps per shot)")
    print(f"{'method':<66}{'BP runs':>9}{'BP steps':>9} | {'runs':>7}{'steps':>8}{'wait':>6}{'max':>5} | {'solves':>7}{'% of shots':>11}")
    print(f"{'':<66}{'per shot, ALL shots':>18} | {'per touched shot':>26} | {'linear solves':>18}")
    for r in rows:
        print(f"{r['name']:<66}{r['runs'] / shots:>9.3f}{r['steps'] / shots:>9.2f} | {r['runs'] / N:>7.1f}"
              f"{r['steps'] / N:>8.0f}{r['wait_mean']:>6.0f}{r['wait_max']:>5} | {r['solves']:>7}{100 * r['solves'] / shots:>10.3f}%")
    print("wait = extra waiting in BP steps per touched shot if every BP run that can run in parallel does (rounds of")
    print("FINISH are one after the other; all runs of a round are awaited). The linear solve is not BP work: see below.")
    looked = np.array([res[g]["_looked"] for g in ids])
    ms = np.array([res[g]["_ms"] for g in ids])
    print(f"\nLINEAR SOLVE: matrix {P.m} x {P.n} (rank {vs_lib.Solver(P).rank}). Columns looked at before the solve is "
          f"complete: median {np.median(looked):.0f} (min {looked.min()}, max {looked.max()}).")
    print(f"Wall time in this numpy code: plain solve {ms[:, 0].mean():.0f} ms, solve + all singles {ms[:, 1].mean():.0f} ms "
          f"(median {np.median(ms[:, 0]):.0f} / {np.median(ms[:, 1]):.0f} ms). One BP step takes about "
          f"{'0.16-0.25' if code == '108' else '0.3-0.4' if code == '144' else '0.05-0.1'} ms here.")
    print(f"wall {time.time() - start:.0f} s")
    return rows


if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    main(code, p, shots, seed, procs, with_finish="nofinish" not in sys.argv[6:])
