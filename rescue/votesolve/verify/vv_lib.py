"""Verifier's own, independent version of the decision step of lane 'votesolve'.

Written from the developer's prose description, not from his code:
  1. votes[j] = how many of the failed guesses contain fault j
  2. order the faults: most votes first, ties: lowest first-attempt belief
     first (belief > 0 means "probably no fault"), then lowest index
  3. Gauss-Jordan over GF(2) on [H[:, order] | s], pivoting on the first
     independent columns in that order -> the plain answer (other faults off)
  4. all singles: for every column that is not a pivot, the answer with that
     one column switched on; return the cheapest of the plain answer and these

No truth anywhere in this file.
"""
import numpy as np

U1 = np.uint64(1)


def pack_rows(A):
    m, k = A.shape
    pad = (-k) % 64
    if pad:
        A = np.hstack([A, np.zeros((m, pad), np.uint8)])
    return np.ascontiguousarray(np.packbits(A, axis=1, bitorder="little")).view(np.uint64).copy()


def gauss_jordan(Hd, s, order, stop_rank=None):
    """Returns (pivot positions in the order, their rows, reduced matrix as
    0/1 bytes with the reduced syndrome as last column, consistent?)."""
    m, n = Hd.shape
    A = np.empty((m, n + 1), np.uint8)
    A[:, :n] = Hd[:, order]
    A[:, n] = s
    M = pack_rows(A)
    used = np.zeros(m, bool)
    pc, pr = [], []
    for c in range(n):
        col = (M[:, c >> 6] >> np.uint64(c & 63)) & U1
        ones = np.flatnonzero(col)
        if ones.size == 0:
            continue
        cand = ones[~used[ones]]
        if cand.size == 0:
            continue
        p = int(cand[0])
        rest = ones[ones != p]
        if rest.size:
            M[rest] ^= M[p]
        used[p] = True
        pc.append(c)
        pr.append(p)
        if stop_rank is not None and len(pc) == stop_rank:
            break
    D = np.unpackbits(M.view(np.uint8), axis=1, bitorder="little")[:, :n + 1]
    ok = not D[~used, n].any()
    return np.array(pc, dtype=np.int64), np.array(pr, dtype=np.int64), D, ok


def rank_of(Hd):
    m, n = Hd.shape
    pc, _, _, _ = gauss_jordan(Hd, np.zeros(m, np.uint8), np.arange(n))
    return len(pc)


def solve(Hd, s, order, w, rank=None):
    """Plain answer and all-singles answer for one column order.
    Returns dict(plain=fault indices, singles=fault indices, looked=columns
    looked at, switched=position in the order of the switched column or -1)."""
    m, n = Hd.shape
    order = np.asarray(order, dtype=np.int64)
    pc, pr, D, ok = gauss_jordan(Hd, s, order, rank)
    if not ok:
        return None
    sred = D[:, n]
    plain = np.sort(order[pc[sred[pr] == 1]])
    # all singles, by brute force on the reduced matrix
    wrow = np.zeros(m)
    wrow[pr] = w[order[pc]]
    ispiv = np.zeros(n, bool)
    ispiv[pc] = True
    T = np.flatnonzero(~ispiv)
    cost0 = float(wrow @ sred)
    E = D[:, T] ^ sred[:, None]               # values of the pivot faults if column t is on
    costT = wrow @ E + w[order[T]]
    j = int(np.argmin(costT))
    if costT[j] < cost0 - 1e-9:
        singles = np.sort(np.concatenate([order[pc[E[pr, j] == 1]], [order[T[j]]]]))
        switched = int(T[j])
    else:
        singles, switched = plain, -1
    return dict(plain=plain, singles=singles, looked=int(pc[-1]) + 1, switched=switched,
                n_candidates=len(T))


def vote_order(votes, llr1):
    return np.lexsort((np.asarray(llr1, dtype=np.float64), -np.asarray(votes, dtype=np.int64)))
