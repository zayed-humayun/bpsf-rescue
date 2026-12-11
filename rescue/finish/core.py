"""FINISH: turn a failed BP attempt into an answer by decoding what is left over.

A BP run that does not converge still ends with a guess g (a set of faults).
The guess explains almost all of the syndrome s. FINISH computes the leftover
syndrome r = s xor H g, runs ordinary BP on r, and if that converges to x it
returns g xor x, which explains s exactly. If the residual run fails too, its
guess is added to g and the step is repeated ("another round"), up to a fixed
number of rounds.

Nothing in this file looks at the true answer. The truth is used only by the
analysis scripts, and there only to score.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys

import numpy as np

sys.path.insert(0, ROOT)
import lab  # noqa: E402


class Finisher:
    """BP decoders and helpers for one code. One instance per process."""

    def __init__(self, code, p):
        self.P = P = lab.Problem(code, p)
        self.H = P.H.astype(np.int32).tocsr()
        self.bp1 = P.new_bp()            # first attempts (100 steps)
        self.bpt = P.new_bp()            # flip retries (100 steps)
        self.bpr = P.new_bp()            # residual runs (step limit set per call)
        self.bpl = P.new_bp()            # long runs for the PATIENCE control
        self.memo = {}                   # residual syndrome -> known BP results

    # ---- small helpers ---------------------------------------------------
    def syn(self, vec):
        """Syndrome of a 0/1 fault vector."""
        return (self.H.dot(vec.astype(np.int32)) & 1).astype(np.uint8)

    def first_attempt(self, s):
        """BP-SF step 1. Returns (guess, steps, converged, oscillation counts)."""
        out, steps, ok = lab.run_bp(self.bp1, s)
        return (np.asarray(out, dtype=np.uint8).copy(), steps, ok,
                np.array(self.bp1.oscillation_counts))

    def retry(self, s, pos):
        """One BP-SF flip retry. Returns (guess, steps, converged); the guess
        includes the flipped faults, so it is a guess for the full syndrome."""
        pos = np.asarray(pos, dtype=np.int64)
        out, steps, ok = lab.run_bp(self.bpt, np.remainder(s + self.P.syndrome_of(pos), 2))
        g = np.asarray(out, dtype=np.uint8).copy()
        g[pos] = 1 - g[pos]
        return g, steps, ok

    def long_run(self, s, pos, max_iter):
        """PATIENCE control: the same run (first attempt if pos is None, else
        the flip retry pos) with a larger step limit.
        Returns (converged, steps, answer indices or None)."""
        self.bpl.max_iter = max_iter
        if pos is None:
            out, steps, ok = lab.run_bp(self.bpl, s)
            g = np.asarray(out, dtype=np.uint8).copy()
        else:
            pos = np.asarray(pos, dtype=np.int64)
            out, steps, ok = lab.run_bp(self.bpl, np.remainder(s + self.P.syndrome_of(pos), 2))
            g = np.asarray(out, dtype=np.uint8).copy()
            g[pos] = 1 - g[pos]
        return ok, steps, (np.flatnonzero(g).astype(np.int32) if ok else None)

    # ---- the residual run --------------------------------------------------
    def residual_bp(self, r, limit):
        """Ordinary BP on the leftover syndrome r with the given step limit.
        BP is deterministic, so results are remembered; a run that converged
        within t steps is the same for every limit >= t."""
        key = r.tobytes()
        known = self.memo.setdefault(key, {})
        hit = known.get(limit)
        if hit is not None:
            return hit
        for other in known.values():
            if other[2] and other[1] <= limit:      # converged early enough
                known[limit] = other
                return other
        self.bpr.max_iter = limit
        out, steps, ok = lab.run_bp(self.bpr, r)
        hit = known[limit] = (np.asarray(out, dtype=np.uint8).copy(), int(steps), bool(ok))
        return hit

    def chain(self, s, guess, rounds, limit):
        """FINISH one failed guess. Returns a dict:
          ans    fault indices of the answer, or None
          hist   one tuple per residual run: (steps, converged, weight of the
                 leftover syndrome before the run, number of faults the run changed)
          stop   'ok' | 'rounds' (out of rounds) | 'stuck' (the leftover syndrome
                 repeated, so more rounds can never help)
        """
        g = guess.copy()
        r = s ^ self.syn(g)
        seen = {r.tobytes()}
        hist = []
        for _ in range(rounds):
            out, steps, ok = self.residual_bp(r, limit)
            hist.append((steps, ok, int(r.sum()), int(out.sum())))
            g ^= out
            if ok:
                return dict(ans=np.flatnonzero(g).astype(np.int32), hist=hist, stop="ok")
            r = s ^ self.syn(g)
            key = r.tobytes()
            if key in seen:
                return dict(ans=None, hist=hist, stop="stuck")
            seen.add(key)
        return dict(ans=None, hist=hist, stop="rounds")

    def describe(self, s, ans):
        """Check an answer and return (class, cost). Raises if it does not
        explain the syndrome."""
        P = self.P
        if not np.array_equal(P.syndrome_of(ans), s):
            raise AssertionError("answer does not explain the syndrome")
        return P.cls_of(ans), P.cost_of(ans)


def pack_chain(F, s, ch):
    """Chain result for storage: adds class and cost of the answer."""
    if ch["ans"] is None:
        return dict(ok=False, hist=ch["hist"], stop=ch["stop"])
    cls, cost = F.describe(s, ch["ans"])
    return dict(ok=True, hist=ch["hist"], stop="ok", cls=cls, cost=cost, sol=ch["ans"])
