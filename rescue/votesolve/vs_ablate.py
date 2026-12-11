"""Ablations of the vote-ordered solve on the no-answer shots of one record set.

Needs pass 1 (vs_collect.py); uses pass 3 (vs_laststeps.py) if it is there.

    python rescue/votesolve/vs_ablate.py 108 0.003 40000 1 [procs]

Layout: decode_shot() computes every variant's answer from the cached failed
attempts (syndrome, guesses, beliefs: no truth). The truth is only used in
main() to count how many answers are in the right class.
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
import vs_lib  # noqa: E402
from vs_lib import order_by  # noqa: E402
from vs_laststeps import load_last  # noqa: E402

_G = {}
ONLY = None          # e.g. ("A", "B8"): run only the orderings whose name starts with one of these

# searches tried after one elimination: key -> (label, arguments of vs_lib.sweep)
SWEEPS = {
    "plain": ("plain solve (non-chosen columns off)", None),
    "s10": ("+ singles of the first 10 non-chosen columns", dict(lam1=10)),
    "s60": ("+ singles of the first 60", dict(lam1=60)),
    "s200": ("+ singles of the first 200", dict(lam1=200)),
    "s600": ("+ singles of the first 600", dict(lam1=600)),
    "s2000": ("+ singles of the first 2000", dict(lam1=2000)),
    "all": ("+ ALL singles", dict(lam1=-1)),
    "all_x2": ("+ all singles, repeated up to 2 times (greedy)", dict(lam1=-1, rounds=2)),
    "all_x5": ("+ all singles, repeated up to 5 times (greedy)", dict(lam1=-1, rounds=5)),
    "cs10": ("+ all singles + pairs of the first 10 (BP-OSD's OSD-CS 10)", dict(lam1=-1, lam2=10)),
    "cs60": ("+ all singles + pairs of the first 60 (OSD-CS 60)", dict(lam1=-1, lam2=60)),
    "e10": ("+ all patterns of the first 10 (OSD-E 10)", dict(exhaustive=10)),
}
BASIC = ("plain", "all")
FULL = tuple(SWEEPS)


def init(code, p):
    P = lab.Problem(code, p)
    _G.update(P=P, S=vs_lib.Solver(P))


def decode_shot(P, S, sh, last=None):
    """Every variant's answer for one shot.
    Returns {ordering name: {sweep key: (cost, class, patterns tried, picks)}} plus
    a few statistics under names that start with '_'. No truth in here."""
    s, G, llr1 = sh["s"], sh["G"], sh["llr1"]
    A, n = G.shape
    out, stat = {}, {}

    def run(name, order, sweeps=BASIC, weights=None, base=None):
        """One elimination in 'order', then the listed searches.
        weights/base: used by the anchored variant (see below)."""
        if ONLY and not name.startswith(ONLY):
            return None
        t0 = time.time()
        syn = s if base is None else (s ^ P.syndrome_of(np.flatnonzero(base))).astype(np.uint8)
        e = vs_lib.eliminate(S.Hd, syn, order, S.rank)
        stat.setdefault("ms_elim", []).append(1000 * (time.time() - t0))
        res = {}
        for sw in sweeps:
            t1 = time.time()
            if SWEEPS[sw][1] is None:
                sol, tried, picks = vs_lib.solution0(e), 1, ()
            else:
                sol, _, tried, picks = vs_lib.sweep(e, P.w if weights is None else weights, **SWEEPS[sw][1])
            if sw == "all":
                stat.setdefault("ms_all", []).append(1000 * (time.time() - t1))
            if base is not None:                       # answer = anchor xor correction
                v = base.copy()
                v[sol] ^= 1
                sol = np.flatnonzero(v)
            assert np.array_equal(P.syndrome_of(sol), s)
            res[sw] = (P.cost_of(sol), P.cls_of(sol), tried, picks)
        out[name] = res
        return e

    u = vs_lib.unsat_counts(P, sh)
    Ln = vs_lib.beliefs(sh, "negate")
    La = vs_lib.beliefs(sh, "assumed")
    votes = G.sum(axis=0).astype(np.int64)
    n20 = min(21, A)
    votes20 = G[:n20].sum(axis=0).astype(np.int64)

    # A. the scout's variants -------------------------------------------------
    run("A0 CONTROL: first attempt's beliefs (BP-OSD's order)", np.argsort(llr1, kind="stable"), FULL)
    e = run("A1 votes of all attempts", order_by(votes, llr1), FULL)
    out["_pivots_A1"] = e.piv_col
    out["_voted"] = int((votes > 0).sum())
    if A > 21:
        run("A2 votes of first attempt + first 20 retries", order_by(votes20, llr1), FULL)
    run("A3 summed beliefs of all attempts (scout's sign rule)", np.argsort(La.sum(axis=0), kind="stable"))
    run("A4 votes, ties by summed beliefs (scout's sign rule)", order_by(votes, La.sum(axis=0)))

    # B. how to weight the votes (ties: first attempt's beliefs) ---------------
    run("B1 votes weighted 1/(1+unsatisfied checks)", order_by((1.0 / (1 + u)) @ G, llr1))
    run("B2 votes weighted exp(-unsatisfied/4)", order_by(np.exp(-(u - u.min()) / 4.0) @ G, llr1))
    by_u = np.argsort(u, kind="stable")
    for k in (5, 20):
        if k < A:
            run(f"B3 votes of the {k} attempts with fewest unsatisfied checks",
                order_by(G[by_u[:k]].sum(axis=0), llr1))
    run("B4 summed beliefs of all attempts (sign flipped on assumed faults)",
        np.argsort(Ln.sum(axis=0), kind="stable"))
    for c in (2, 10):
        run(f"B5 summed beliefs clipped to +-{c}", np.argsort(np.clip(Ln, -c, c).sum(axis=0), kind="stable"))
    prob = 1.0 / (1.0 + np.exp(np.clip(Ln, -50, 50)))            # each attempt's fault probability
    run("B6 mean fault probability over attempts", order_by(prob.mean(axis=0), llr1))
    run("B7 votes, then mean fault probability inside a tie", order_by(votes, -prob.mean(axis=0)))
    if last is not None:                                         # attempts x steps x faults
        for k in (1, 2, 4):
            run(f"B8 votes of first attempt + first 20 retries, last {k} BP step(s) of each",
                order_by(last[:, -k:, :].sum(axis=(0, 1)), llr1))

    # C. how many retries are needed -------------------------------------------
    for N in (0, 5, 10, 20, 50, 100):
        if N + 1 <= A:
            run(f"C1 votes of first attempt + first {N} retries", order_by(G[:N + 1].sum(axis=0), llr1))
    if A > 21:
        run("C2 votes of first attempt + LAST 20 retries", order_by(G[0].astype(int) + G[-20:].sum(axis=0), llr1))
        run("C3 votes of first attempt + 20 retries spread over all sizes",
            order_by(G[0].astype(int) + G[1::5].sum(axis=0), llr1))
    run("C4 votes of the retries without the first attempt", order_by(G[1:].sum(axis=0), llr1))

    # D. tie-breaking (votes of all attempts) -----------------------------------
    run("D1 ties by the prior cost of the fault (cheapest first)", order_by(votes, P.w))
    run("D2 ties by column index (no information)", order_by(votes, np.arange(n)))
    run("D3 ties by first attempt's oscillation count (most first)", order_by(votes, -sh["osc1"]))
    run("D4 ties by summed beliefs (sign flipped on assumed faults)", order_by(votes, Ln.sum(axis=0)))

    # G. anchored: keep the best failed guess, solve only what is left ----------
    # answer = g xor x with H x = s xor H g. Columns ordered by how many attempts
    # disagree with g on that fault; the judge of the search is the cost of the
    # whole answer, i.e. switching x_j costs +w_j if g_j = 0 and -w_j if g_j = 1.
    g = G[by_u[0]].astype(np.uint8)
    sgn = 1.0 - 2.0 * g
    disagree = np.where(g == 1, A - votes, votes)
    run("G1 anchored on the guess with fewest unsatisfied checks", order_by(disagree, llr1 * sgn),
        BASIC, weights=P.w * sgn, base=g)
    out["_unsat"] = (int(u.min()), float(np.median(u)))
    out["_ms"] = (float(np.mean(stat["ms_elim"])), float(np.mean(stat["ms_all"])))
    return out


def job(args):
    gid, cdir = args
    sh = vs_lib.load_shot(cdir, gid)
    lp = os.path.join(cdir, f"last_{gid}.npz")
    last = load_last(cdir, gid) if os.path.exists(lp) else None
    return gid, decode_shot(_G["P"], _G["S"], sh, last)


if __name__ == "__main__":
    code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    tag = ""
    if len(sys.argv) > 6:                      # e.g. "A1,A2,B8": only these orderings
        ONLY = tuple(sys.argv[6].split(","))
        tag = "_" + sys.argv[6].replace(",", "_")
    start = time.time()
    R = lab.records(code, p, shots=shots, seed=seed)
    P = lab.Problem(code, p)
    cdir = vs_lib.cache_dir(code, p, shots, seed)
    ids = [g for g in vs_lib.no_answer_ids(R) if os.path.exists(os.path.join(cdir, f"shot_{g}.npz"))]
    with mp.Pool(procs, initializer=init, initargs=(code, p)) as pool:
        res = dict(pool.map(job, [(g, cdir) for g in ids], chunksize=2))
    with open(os.path.join(vs_lib.HERE, f"ablate_{code}_p{p}_n{shots}_s{seed}{tag}.pkl"), "wb") as f:
        pickle.dump(res, f)

    # ---- scoring (the only place where the truth is used) ----
    base, mc = int(R.fail_serial.sum()), int(R.fail_mincost.sum())
    N = len(ids)
    true = {g: int(R.true_cls[g]) for g in ids}
    tcost = {g: float(R.true_cost[g]) for g in ids}

    def score(nm, sw):
        have = [g for g in ids if nm in res[g] and sw in res[g][nm]]
        right = sum(res[g][nm][sw][1] == true[g] for g in have)
        cheaper = sum(res[g][nm][sw][1] != true[g] and res[g][nm][sw][0] < tcost[g] - 1e-6 for g in have)
        return right, cheaper, len(have)

    print(f"code {code}, p={p}, {shots:,} shots (seed {seed}): BP-SF fails {base} times (repository rule), "
          f"{mc} (lowest-cost rule); no-answer shots: {len(vs_lib.no_answer_ids(R))}, cached {N}")
    print("Numbers are no-answer shots answered in the TRUE class ('right'); every variant answers every shot.")
    print("'whole' = whole-decoder failures if the no-answer shots are handled this way (repository rule elsewhere).")
    print("'cheaper' = wrong answers that cost LESS than the true faults (a better search cannot fix those).\n")
    print("TABLE 1: orderings. Each is solved plainly and with the all-singles search.")
    print(f"{'ordering':<76}{'plain':>6}{'whole':>6}{'+all singles':>14}{'whole':>6}{'vs BP-SF':>9}{'cheaper':>8}")
    names = [k for k in res[ids[0]] if not k.startswith("_")]
    for nm in names:
        r0, _, h = score(nm, "plain")
        r1, ch, _ = score(nm, "all")
        tag = "" if h == N else f" [{h} shots]"
        print(f"{nm + tag:<76}{r0:>6}{base - r0:>6}{r1:>14}{base - r1:>6}{100 * (-r1) / base:>+8.0f}%{ch:>8}")
    print("\nTABLE 2: how much search, for three orderings (right answers of the no-answer shots; in brackets: cheaper)")
    full = [nm for nm in names if len(res[ids[0]][nm]) == len(FULL)]
    print(f"{'search':<62}" + "".join(f"{nm[:2]:>12}" for nm in full))
    for sw in FULL:
        cells = []
        for nm in full:
            r, ch, _ = score(nm, sw)
            cells.append(f"{r} ({ch})")
        print(f"{SWEEPS[sw][0]:<62}" + "".join(f"{c:>12}" for c in cells))
    print("   columns: " + "; ".join(nm for nm in full))

    piv = [res[g]["_pivots_A1"] for g in ids]
    looked = np.array([p_[-1] + 1 for p_ in piv])
    q = lambda f: np.array([p_[int(f * (len(p_) - 1))] + 1 for p_ in piv])
    print(f"\nvote-ordered solve (A1): matrix {P.m} x {P.n}, rank {len(piv[0])}; faults with at least one vote: "
          f"median {np.median([res[g]['_voted'] for g in ids]):.0f}")
    print(f"columns looked at until the solve is complete: median {np.median(looked):.0f}, "
          f"min {looked.min()}, max {looked.max()}")
    print(f"columns looked at until 50% / 90% / 99% of the independent columns are found: median "
          f"{np.median(q(0.5)):.0f} / {np.median(q(0.9)):.0f} / {np.median(q(0.99)):.0f}")
    picks = [res[g]["A1 votes of all attempts"]["all"][3] for g in ids]
    used = np.array([p_[0] for p_ in picks if len(p_)])
    print(f"all-singles search (A1): a single column was switched on in {len(used)} of {N} shots; its position in the "
          f"order: median {np.median(used) if len(used) else float('nan'):.0f}, max {used.max() if len(used) else 0}; "
          f"patterns tried per shot: {res[ids[0]]['A1 votes of all attempts']['all'][2]}")
    print(f"unsatisfied checks of the best failed guess: median {np.median([res[g]['_unsat'][0] for g in ids]):.0f}; "
          f"of a typical one: median {np.median([res[g]['_unsat'][1] for g in ids]):.0f}")
    print(f"wall time in this numpy code: elimination {np.mean([res[g]['_ms'][0] for g in ids]):.0f} ms, "
          f"all-singles search {np.mean([res[g]['_ms'][1] for g in ids]):.0f} ms per solve (shared machine)")
    print(f"wall {time.time() - start:.0f} s")
