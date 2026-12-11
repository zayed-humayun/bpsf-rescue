"""Decoders built on the flooding memory-BP engine (dmembp.DMem).

All of them are my own re-implementations from the papers' text; the authors'
GPU code is not public and IBM's relay-bp package is not installed here.

  relay()   Relay-BP (arXiv 2506.01779): a chain of memory-BP runs ("legs").
            Leg 0 has one memory strength for all faults; every later leg
            draws a fresh random strength per fault and starts from the
            previous leg's beliefs.  Stops after S answers; lowest cost wins.
  newsf()   the newer BP-SF (arXiv 2610.13879): plain BP (80 steps), then up
            to 100 flip retries, each a memory-BP run (60 steps) that starts
            from the failed first attempt's beliefs.  First converged retry
            in list order is returned.
  finish()  rescue A on the failed guesses: plain BP on what is left over.
  votes / solve: rescue B, see rescue/votesolve/verify/vv_lib.py.

Nothing in this file sees the true error.
"""
import sys
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "rescue/dmem")
sys.path.insert(0, "rescue/votesolve/verify")
import lab            # noqa: E402
import dmembp         # noqa: E402
import vv_lib         # noqa: E402

G_LO, G_HI = -0.24, 0.66     # newer BP-SF: range of the random memory strengths
G0 = 0.125                   # Relay-BP: strength of the first leg (144 and 288 codes)
# Relay-BP: range of the random strengths, as published per code (Fig. 2 of the paper)
RELAY_RANGE = {"144": (-0.24, 0.66), "288": (-0.161, 0.815)}


class Dec:
    def __init__(self, P):
        self.P = P
        self.H = P.H
        self.N = P.H.shape[1]
        self.eng = dmembp.DMem(P.H, P.priors)
        self.w = P.w
        self._Hd = None
        self._rank = None
        # the authors run the 288 code with the serial schedule (random order)
        self.serial = (P.cfg.get("scheduling") == "serial")

    # ---- the code's own plain BP, as the repository's BP-SF uses it ---------
    def plain(self, s, limit, ctx, count_osc=False):
        """ctx = [shot seed, counter]; the counter makes every serial run of a
        shot use its own random order, reproducibly."""
        if self.serial:
            ctx[1] += 1
            return self.eng.run_serial(s, limit, (int(ctx[0]) * 1000003 + ctx[1]) % (2 ** 62),
                                       count_osc=count_osc)
        return self.eng.run(s, limit, count_osc=count_osc)

    def retries_plain(self, s, osc, set_seed, ctx, limit=100):
        """One wave of the original BP-SF's flip retries (plain BP each).
        Returns (answer or None, index of the answering retry, failed guesses, steps)."""
        _, sets = lab.trial_sets(self.P, osc, set_seed)
        failed, steps = [], 0
        for k, pos in enumerate(sets):
            t = np.zeros(self.N, dtype=np.uint8)
            t[np.asarray(pos, dtype=np.int64)] = 1
            ok, st, g, _, _ = self.plain(s ^ self.synd(t), limit, ctx)
            steps += st
            g ^= t
            if ok:
                return g, k, failed, steps
            failed.append(g)
        return None, -1, failed, steps

    # ---- small helpers ----------------------------------------------------
    def synd(self, g):
        return np.asarray((self.H @ g.astype(np.int32)) % 2, dtype=np.uint8)

    def cost(self, g):
        return float(self.w @ g)

    def cls(self, g):
        return self.P.cls_of(np.flatnonzero(g))

    # ---- Relay-BP -----------------------------------------------------------
    def relay(self, s, rng, S=5, legs=601, T0=80, Tr=60, alpha=1.0, gammas=None, ibm=False):
        """Returns (answers, steps, legs_used); answers = [(leg, guess)] in
        the order found (answers[0] is what Relay-BP with S=1 returns).
        The paper uses 301 legs for S=1 and 601 legs for S=5; its message
        formula has no scaling (alpha=1); alpha<=0 gives 1-2^-t instead.
        gammas: optional array (legs x faults) of memory strengths to use in
        place of random ones (row j for leg j); ibm: do the arithmetic in the
        order of IBM's relay-bp package (both used by check_relay_official.py)."""
        eng, N = self.eng, self.N
        lo, hi = RELAY_RANGE.get(self.P.code, RELAY_RANGE["144"])
        sols = []
        ok, st, g, out, _ = eng.run(s, T0, gamma=np.full(N, G0), alpha=alpha, ibm=ibm)
        steps = st
        if ok:
            sols.append((0, g))
        leg = 1
        while len(sols) < S and leg < legs:
            gam = rng.uniform(lo, hi, N) if gammas is None else gammas[leg]
            ok, st, g, out, _ = eng.run(s, Tr, gamma=gam, init_out=out, alpha=alpha, ibm=ibm)
            steps += st
            if ok:
                sols.append((leg, g))
            leg += 1
        return sols, steps, leg

    # ---- newer BP-SF --------------------------------------------------------
    def first_attempt(self, s, T0=80):
        return self.eng.run(s, T0, count_osc=True)

    def retries(self, s, osc, out0, seed, rng, Tt=60, stop_at_first=True):
        """One wave of flip retries (same flip-set rule as the repository).
        Returns (answer or None, index of the answering retry, failed guesses, steps)."""
        _, sets = lab.trial_sets(self.P, osc, seed)
        failed, steps = [], 0
        for k, pos in enumerate(sets):
            pos = np.asarray(pos, dtype=np.int64)
            t = np.zeros(self.N, dtype=np.uint8)
            t[pos] = 1
            ok, st, g, _, _ = self.eng.run(s ^ self.synd(t), Tt,
                                           gamma=rng.uniform(G_LO, G_HI, self.N), init_out=out0)
            steps += st
            g ^= t                      # undo the flips
            if ok:
                return g, k, failed, steps
            failed.append(g)
        return None, -1, failed, steps

    # ---- rescue A: finish the failed guesses -------------------------------
    def finish(self, s, guesses, rounds=3, limit=100, bp=None):
        """Returns (best answer or None, number of guesses finished, steps,
        per-round count of finished guesses).  bp(residual) is the plain BP
        to finish with (default: flooding min-sum, limit steps)."""
        if bp is None:
            bp = lambda res: self.eng.run(res, limit)   # noqa: E731
        best, bestc, nfin, steps = None, None, 0, 0
        per_round = [0] * rounds
        memo = {}
        for g0 in guesses:
            g = g0.copy()
            for r in range(rounds):
                res = s ^ self.synd(g)
                key = res.tobytes()
                if key not in memo:
                    ok, st, d, _, _ = bp(res)
                    steps += st
                    memo[key] = (ok, d)
                ok, d = memo[key]
                g = g ^ d
                if ok:
                    nfin += 1
                    per_round[r] += 1
                    c = self.cost(g)
                    if bestc is None or c < bestc - 1e-9:
                        best, bestc = g.copy(), c
                    break
        return best, nfin, steps, per_round

    # ---- rescue B: vote-ordered solve + all singles -------------------------
    def solve(self, s, votes, belief):
        """Returns dict(plain, singles) of 0/1 answers, or None."""
        if self._Hd is None:
            self._Hd = np.asarray(self.H.toarray() % 2, dtype=np.uint8)
            self._rank = vv_lib.rank_of(self._Hd)
        order = vv_lib.vote_order(votes, belief)
        r = vv_lib.solve(self._Hd, s, order, self.w, self._rank)
        if r is None:
            return None
        out = {}
        for k in ("plain", "singles"):
            v = np.zeros(self.N, dtype=np.uint8)
            v[r[k]] = 1
            out[k] = v
        return out
