"""Vote-ordered solve: shared pieces.

Vocabulary (see lab.py): a "no-answer shot" is a shot where neither BP's first
attempt nor any BP-SF retry converged. Every failed attempt still ends with a
guess (a 0/1 vector over the faults) and with beliefs (one number per fault,
positive = probably no fault).

This file holds
  cache_dir / load_shot      where the regenerated failed attempts are kept
  eliminate                  the linear solve over GF(2) with columns taken in
                             a chosen order (what BP-OSD calls OSD-0), bit-packed
  sweep                      the small search around that solve (flip a few
                             non-chosen columns in, lowest cost wins)
  order_by                   turn scores (votes) into a column order

Nothing in this file touches the truth.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, ROOT)
import lab  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ONE = np.uint64(1)


def cache_dir(code, p, shots, seed):
    d = os.path.join(HERE, "cache", f"{code}_p{p}_n{shots}_s{seed}")
    os.makedirs(d, exist_ok=True)
    return d


def no_answer_ids(R):
    """Shots where no attempt converged. Known to the decoder (no truth used)."""
    return [int(g) for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]


def load_shot(cdir, gid):
    """The cached failed attempts of one no-answer shot.
    G     attempts x faults, 0/1: the guess of every failed attempt (row 0 is
          the first attempt, rows 1.. are the retries in BP-SF's order, with the
          assumed faults already flipped back in)
    L     attempts x faults: BP's final beliefs in the same order, RAW (for a
          retry these are beliefs about the fault pattern that is left after
          assuming the flipped faults; see beliefs())
    llr1  the first attempt's beliefs in full precision
    osc1  the first attempt's oscillation counts
    flips list of index arrays: the faults each attempt assumed (empty for row 0)
    """
    z = np.load(os.path.join(cdir, f"shot_{gid}.npz"))
    n = int(z["n"])
    G = np.unpackbits(z["Gp"], axis=1, bitorder="little")[:, :n]
    ptr = z["flip_ptr"]
    flips = [z["flip_idx"][ptr[a]:ptr[a + 1]] for a in range(len(ptr) - 1)]
    return dict(gid=gid, s=z["s"], G=G, L=z["L"], llr1=z["llr1"], osc1=z["osc1"],
                steps=z["steps"], flips=flips)


def beliefs(sh, convention="negate"):
    """Beliefs of every attempt about the ORIGINAL faults.
    A retry assumed some faults happened and decoded the rest, so for those
    faults its belief must be turned around.
      'negate'  flip the sign (consistent with how the guess is flipped)
      'assumed' minus the absolute value (the scout's choice: "the retry
                assumed these faults happened")
    """
    L = sh["L"].astype(np.float64).copy()
    for a, pos in enumerate(sh["flips"]):
        if len(pos):
            L[a, pos] = -L[a, pos] if convention == "negate" else -np.abs(L[a, pos])
    return L


def unsat_counts(P, sh):
    """Unsatisfied checks left by each failed guess."""
    syn = (P.H @ sh["G"].T.astype(np.int32)) % 2          # checks x attempts
    return (syn != sh["s"][:, None]).sum(axis=0)


# ---------------------------------------------------------------------------
# the linear solve
# ---------------------------------------------------------------------------
def _pack(A):
    m, nb = A.shape
    pad = (-nb) % 64
    if pad:
        A = np.concatenate([A, np.zeros((m, pad), np.uint8)], axis=1)
    return np.ascontiguousarray(np.packbits(A, axis=1, bitorder="little")).view(np.uint64)


def _lowbit(x, start):
    """Lowest set bit of the python int x at position >= start, or -1."""
    x >>= start
    if x == 0:
        return -1
    return start + ((x & -x).bit_length() - 1)


class Elim:
    """Result of eliminate(). Positions are positions IN THE ORDER.
    piv_col   positions of the chosen (independent) columns, increasing
    piv_row   the row each chosen column was reduced to
    looked    number of columns the solve had to look at (last chosen + 1)
    sred      the syndrome after the same row operations
    M         the reduced matrix, bit-packed (needed only for the sweep)
    """


def eliminate(Hd, s, order, rank):
    """Reduce [H[:, order] | s] by row operations, taking the first independent
    columns in 'order' as pivots, until 'rank' pivots are found.
    Cost: one pass over the columns up to the last pivot; every pivot adds one
    packed row to about half of the other rows."""
    m, n = Hd.shape
    A = np.empty((m, n + 1), np.uint8)
    A[:, :n] = Hd[:, order]
    A[:, n] = s
    M = _pack(A)
    free = np.ones(m, bool)
    piv_col, piv_row = [], []
    nwords = (n + 63) // 64
    for wd in range(nwords):
        if len(piv_col) == rank:
            break
        b = 0
        while b < 64:
            colw = M[:, wd]
            mask = int(np.bitwise_or.reduce(colw[free])) if free.any() else 0
            b = _lowbit(mask, b)
            if b < 0 or wd * 64 + b >= n:
                break
            bit = (colw >> np.uint64(b)) & ONE
            rows = np.flatnonzero(bit)
            p = rows[free[rows]][0]
            others = rows[rows != p]
            if len(others):
                M[others] ^= M[p]
            free[p] = False
            piv_col.append(wd * 64 + b)
            piv_row.append(int(p))
            if len(piv_col) == rank:
                break
            b += 1
    e = Elim()
    e.m, e.n, e.M = m, n, M
    e.piv_col = np.array(piv_col, dtype=np.int64)
    e.piv_row = np.array(piv_row, dtype=np.int64)
    e.looked = int(piv_col[-1]) + 1 if piv_col else 0
    e.sred = ((M[:, n >> 6] >> np.uint64(n & 63)) & ONE).astype(np.uint8)
    e.ok = not e.sred[free].any()        # False if s cannot be explained
    e.order = np.asarray(order)
    e.D = None
    return e


def gf2_rank(Hd):
    m, n = Hd.shape
    e = eliminate(Hd, np.zeros(m, np.uint8), np.arange(n), m)
    return len(e.piv_col)


def solution0(e):
    """The plain solve: non-chosen columns are 0. Fault indices or None."""
    if not e.ok:
        return None
    on = e.sred[e.piv_row].astype(bool)
    return np.sort(e.order[e.piv_col[on]])


def reduced(e):
    """The reduced matrix as plain 0/1 bytes (checks x faults, columns in the order)."""
    if getattr(e, "D", None) is None:
        e.D = np.unpackbits(e.M.view(np.uint8), axis=1, bitorder="little")[:, :e.n]
    return e.D


def sweep(e, w, lam1=0, lam2=0, exhaustive=0, rounds=1):
    """Small search around the plain solve, lowest cost wins.
    The non-chosen columns are taken in the order (so the first ones are the
    faults the order thought most likely but that were dependent on earlier
    columns). Switching a non-chosen column on changes the values of the chosen
    columns by that column's reduced form, so every candidate's cost is read
    off the reduced matrix without solving again. Tried patterns:
      singles     every single one of the first lam1 non-chosen columns
                  switched (lam1 = -1: all of them, as BP-OSD's combination
                  sweep does). With rounds > 1 the best single is kept and the
                  singles are tried again from there, up to 'rounds' times, as
                  long as the cost goes down (a greedy descent).
      pairs       every pair among the first lam2 (from the plain solve)
      exhaustive  every pattern over the first 'exhaustive' (2**q patterns)
    Returns (fault indices, cost, number of patterns tried, positions in the
    order of the non-chosen columns that ended up switched on)."""
    if not e.ok:
        return None, np.inf, 0, ()
    m, n = e.m, e.n
    is_piv = np.zeros(n, bool)
    is_piv[e.piv_col] = True
    T = np.flatnonzero(~is_piv)                       # non-chosen, in order
    wrow = np.zeros(m)
    wrow[e.piv_row] = w[e.order[e.piv_col]]
    D = reduced(e)
    red = e.sred.copy()                               # current values of the chosen columns (by row)
    on = np.zeros(n, bool)                            # non-chosen columns currently switched on
    cost0 = float(wrow @ red)
    best_cost, tried = cost0, 1
    if lam1:
        t1 = T if lam1 < 0 else T[:lam1]
        if len(t1):
            B = D[:, t1].astype(np.float64)
            wt = w[e.order[t1]]
            for _ in range(rounds):
                # cost change of switching each candidate column
                delta = (wrow * (1.0 - 2.0 * red)) @ B + wt * (1.0 - 2.0 * on[t1])
                tried += len(t1)
                j = int(np.argmin(delta))
                if delta[j] >= -1e-9:
                    break
                red ^= D[:, t1[j]]
                on[t1[j]] ^= True
                best_cost += float(delta[j])
    best_on = np.flatnonzero(on)
    s0 = e.sred.astype(np.int64)
    if lam2 and len(T) >= 2:
        t2 = T[:lam2]
        B = D[:, t2].astype(np.int64)
        pairs = np.array(list(itertools.combinations(range(len(t2)), 2)))
        E = (s0[:, None] + B[:, pairs[:, 0]] + B[:, pairs[:, 1]]) % 2
        c2 = wrow @ E + w[e.order[t2[pairs[:, 0]]]] + w[e.order[t2[pairs[:, 1]]]]
        tried += len(pairs)
        j = int(np.argmin(c2))
        if c2[j] < best_cost - 1e-9:
            best_cost, best_on = float(c2[j]), t2[pairs[j]]
    if exhaustive and len(T):
        tq = T[:exhaustive]
        q = len(tq)
        B = D[:, tq].astype(np.int64)                 # m x q
        pats = ((np.arange(1 << q)[:, None] >> np.arange(q)) & 1).astype(np.int64)
        E = (s0[None, :] + pats @ B.T) % 2
        cq = E @ wrow + pats @ w[e.order[tq]]
        tried += len(pats) - 1
        j = int(np.argmin(cq))
        if cq[j] < best_cost - 1e-9:
            best_cost, best_on = float(cq[j]), tq[pats[j].astype(bool)]
    red = e.sred.copy()
    if len(best_on):
        red ^= np.bitwise_xor.reduce(D[:, best_on], axis=1)
    onp = red[e.piv_row].astype(bool)
    idx = np.concatenate([e.order[e.piv_col[onp]], e.order[best_on]]).astype(np.int64)
    return np.sort(idx), best_cost, tried, tuple(int(x) for x in best_on)


def order_by(score, tie):
    """Columns sorted by score, highest first; ties by 'tie', lowest first."""
    return np.lexsort((tie, -np.asarray(score, dtype=np.float64)))


class Solver:
    """Everything fixed for one code: dense H, its rank, the costs."""

    def __init__(self, P):
        self.P = P
        self.Hd = P.H.toarray().astype(np.uint8)
        self.rank = gf2_rank(self.Hd)

    def solve(self, s, order, **sw):
        """Solve with columns in 'order'; sw = arguments of sweep() (none: plain solve).
        Returns dict(sol, cost, cls, looked, tried, picks) or None.
        The answer is checked against the syndrome before it is returned."""
        P = self.P
        e = eliminate(self.Hd, s, order, self.rank)
        if sw:
            sol, cost, tried, picks = sweep(e, P.w, **sw)
        else:
            sol, tried, picks = solution0(e), 1, ()
        if sol is None:
            return None
        assert np.array_equal(P.syndrome_of(sol), s)
        if sw:
            assert abs(cost - P.cost_of(sol)) < 1e-6 * max(1.0, cost)
        return dict(sol=sol, cost=P.cost_of(sol), cls=P.cls_of(sol), looked=e.looked, tried=tried, picks=picks)
