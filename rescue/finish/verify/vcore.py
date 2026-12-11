"""Independent re-implementation of the FINISH rescue step (verifier's copy).

Nothing in this file reads the truth. A worker gets only: shot id, syndrome,
and the seed that reproduces BP-SF's flip sets for that shot.

  guesses(s, seed)             BP-SF's 101 runs redone (first attempt + 100 flip
                               retries); every one must fail on a no-answer shot
  finish(s, g, rounds, limit)  the rescue for ONE failed guess g:
                                   r = s xor H g ; x = BP(r, limit steps) ; g = g xor x
                               repeated up to `rounds` times; answer when BP converges
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import sys

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/scouts")
import lab  # noqa: E402

WAVE_SEED = 7919      # wave w of extra retries uses seed + 7919 * (w - 1) (same as the scout)


class V:
    def __init__(self, code, p):
        self.P = P = lab.Problem(code, p)
        self.Hi = P.H.astype(np.int32).tocsr()
        self.bp_first = P.new_bp()
        self.bp_retry = P.new_bp()
        self.bp_res = P.new_bp()
        self.bp_long = P.new_bp()
        self.cache = {}
        self.Hd = None

    def syn(self, g):
        return (self.Hi.dot(g.astype(np.int32)) % 2).astype(np.uint8)

    # ---- BP-SF's own runs ------------------------------------------------
    def first(self, s):
        out, steps, ok = lab.run_bp(self.bp_first, s)
        return (np.array(out, dtype=np.uint8), int(steps), bool(ok),
                np.array(self.bp_first.oscillation_counts), np.array(self.bp_first.log_prob_ratios, dtype=float))

    def flip_run(self, bp, s, pos):
        """One flip retry. Returns (guess for the FULL syndrome, steps, converged)."""
        pos = np.asarray(pos, dtype=np.int64)
        s2 = s.copy()
        s2 ^= self.P.syndrome_of(pos)
        out, steps, ok = lab.run_bp(bp, s2)
        g = np.array(out, dtype=np.uint8)
        g[pos] ^= 1
        return g, int(steps), bool(ok)

    def guesses(self, s, seed):
        g0, t0, ok0, osc, llr = self.first(s)
        _, sets = lab.trial_sets(self.P, osc, seed)
        gs, st, oks = [g0], [t0], [ok0]
        for pos in sets:
            g, t, ok = self.flip_run(self.bp_retry, s, pos)
            gs.append(g)
            st.append(t)
            oks.append(ok)
        return gs, st, oks, osc, llr

    # ---- the rescue --------------------------------------------------------
    def res_bp(self, r, limit):
        key = (r.tobytes(), limit)
        hit = self.cache.get(key)
        if hit is None:
            self.bp_res.max_iter = limit
            out, steps, ok = lab.run_bp(self.bp_res, r)
            hit = self.cache[key] = (np.array(out, dtype=np.uint8), int(steps), bool(ok))
        return hit

    def finish(self, s, g, rounds, limit):
        """Returns (answer as fault indices or None, [steps of each residual run])."""
        g = g.copy()
        steps = []
        r = s ^ self.syn(g)
        seen = {r.tobytes()}
        for _ in range(rounds):
            x, t, ok = self.res_bp(r, limit)
            steps.append(t)
            g ^= x
            if ok:
                return np.flatnonzero(g).astype(np.int32), steps
            r = s ^ self.syn(g)
            if r.tobytes() in seen:        # the leftover repeats: BP is deterministic, nothing new can come
                break
            seen.add(r.tobytes())
        return None, steps

    def check(self, s, ans):
        """(class, cost) of an answer; raises if it does not explain the syndrome."""
        if not np.array_equal(self.P.syndrome_of(ans), s):
            raise AssertionError("answer does not explain the syndrome")
        return int(self.P.cls_of(ans)), float(self.P.cost_of(ans))

    def osd0(self, s, llr):
        """Plain OSD-0: solve the check equations taking columns in the order of
        the first attempt's beliefs (most likely fault first)."""
        from rescue_scout import solve_in_order
        if self.Hd is None:
            self.Hd = self.P.H.toarray().astype(np.uint8)
        order = np.argsort(llr, kind="stable")
        sol = solve_in_order(self.Hd, s, order)
        if sol is None:
            return None
        return self.check(s, sol)


_V = {}


def get(code, p):
    if (code, p) not in _V:
        _V[(code, p)] = V(code, p)
    return _V[(code, p)]


CONFIGS = ((100, 3), (20, 5))       # (step limit, rounds): the developer's headline and 'cheap' settings


def job(args):
    kind, code, p, gid, s, seed = args
    import time
    t0 = time.time()
    v = get(code, p)
    v.cache.clear()
    if kind == "main":
        gs, st, oks, osc, llr = v.guesses(s, seed)
        assert not any(oks), "a no-answer shot must have no converged run"
        unsat = np.array([int((v.syn(g) ^ s).sum()) for g in gs], dtype=np.int32)
        out = dict(gid=gid, gsteps=np.array(st), unsat=unsat, cfg={})
        for limit, rounds in CONFIGS:
            rows = []
            for g in gs:
                ans, steps = v.finish(s, g, rounds, limit)
                if ans is None:
                    rows.append((False, steps, -1, np.inf, 0))
                else:
                    cls, cost = v.check(s, ans)
                    rows.append((True, steps, cls, cost, hash(ans.tobytes())))
            out["cfg"][(limit, rounds)] = rows
        out["osd0"] = v.osd0(s, llr)
        out["wall"] = time.time() - t0
        return kind, out
    if kind == "waves":
        g0, t0_, ok0, osc, llr = v.first(s)
        assert not ok0
        waves = {}
        for w in (2, 3, 4):
            _, sets = lab.trial_sets(v.P, osc, seed + WAVE_SEED * (w - 1))
            rows = []
            for pos in sets:
                g, t, ok = v.flip_run(v.bp_retry, s, pos)
                if ok:
                    cls, cost = v.check(s, np.flatnonzero(g))
                    rows.append((True, max(t, 1), cls, cost))
                else:
                    rows.append((False, t, -1, np.inf))
            waves[w] = rows
        return kind, dict(gid=gid, waves=waves, wall=time.time() - t0)
    if kind == "patience":
        v.bp_long.max_iter = 400
        out, t, ok = lab.run_bp(v.bp_long, s)
        # the flip sets come from the ordinary 100-step first attempt
        g0, t0_, ok0, osc, llr = v.first(s)
        assert not ok0
        _, sets = lab.trial_sets(v.P, osc, seed)
        rows = []
        g = np.array(out, dtype=np.uint8)
        if ok:
            cls, cost = v.check(s, np.flatnonzero(g))
            rows.append((True, int(t), cls, cost))
        else:
            rows.append((False, int(t), -1, np.inf))
        for pos in sets:
            g, t, ok = v.flip_run(v.bp_long, s, pos)
            if ok:
                cls, cost = v.check(s, np.flatnonzero(g))
                rows.append((True, t, cls, cost))
            else:
                rows.append((False, t, -1, np.inf))
        return kind, dict(gid=gid, patience=rows, wall=time.time() - t0)
    raise ValueError(kind)
