"""Shared test bench for trying decoder ideas against BP-SF.

Place this file in the root of the BP-SF repository (next to mybp.py).

It gives every experiment the same things:

  Problem(code, p)        the code, its detector error model as matrices,
                          costs of faults, helpers (class, cost, syndrome)
  records(code, p, ...)   a cached table of shots decoded by ordinary BP-SF
                          with EVERYTHING kept: the syndrome, the true faults,
                          the first attempt's answer, and every retry's answer
  compare(new, base, ..)  paired comparison of two failure flags per shot

Nothing here looks at the true answer while decoding. The truth is stored
only so that results can be scored afterwards.

Vocabulary
  answer    a set of faults (column indices) that explains the syndrome
  class     the logical class of an answer: its observable flips packed in
            one integer. A shot is a logical failure if class != true class.
  cost      sum over the answer's faults of ln((1 - p_j) / p_j); lower cost
            means the answer is more likely
  hard shot a shot whose first BP attempt did not converge within max_iter
"""
import os
import pickle
import random
import time

import numpy as np

CODES = {
    "72": dict(l=6, m=6, d=6, a_x=[3], a_ys=[1, 2], b_xs=[1, 2], b_y=[3],
               topk=20, w_min=1, w_max=4, n_sample=5),
    "108": dict(l=9, m=6, d=10, a_x=[3], a_ys=[1, 2], b_xs=[1, 2], b_y=[3],
                topk=50, w_min=1, w_max=10, n_sample=10),
    "144": dict(l=12, m=6, d=12, a_x=[3], a_ys=[1, 2], b_xs=[1, 2], b_y=[3],
                topk=50, w_min=1, w_max=10, n_sample=10),
    # [[288,12,18]], settings copied from the repository's bpsf_circ.sh
    # (the only code the authors run with the serial BP schedule)
    "288": dict(l=12, m=12, d=18, a_x=[3], a_ys=[2, 7], b_xs=[1, 2], b_y=[3],
                topk=50, w_min=1, w_max=10, n_sample=10, scheduling="serial"),
}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def run_bp(bpd, syndrome):
    """One BP run. Returns (output vector, steps used, converged)."""
    out = bpd.decode(syndrome)
    steps = bpd.iter if syndrome.any() else 0   # zero syndrome leaves a stale counter
    return out, steps, bool(bpd.converge)


class Problem:
    """One code at one physical error rate."""

    def __init__(self, code, p, max_iter=100, scheduling=None):
        from codes_q import create_bivariate_bicycle_codes
        from stim_circ import bb_mem_circuit, dem_to_check_matrices
        if scheduling is None:      # the authors' setting for this code
            scheduling = CODES[code].get("scheduling", "parallel")
        cfg = dict(CODES[code], p=p, max_iter=max_iter, scheduling=scheduling)
        self.code, self.p, self.cfg, self.d = code, p, cfg, cfg["d"]
        bb = create_bivariate_bicycle_codes(cfg["l"], cfg["m"], cfg["a_x"],
                                            cfg["a_ys"], cfg["b_xs"], cfg["b_y"])
        circ = bb_mem_circuit(bb, 2 * cfg["l"] * cfg["m"], cfg["d"], None, p)
        self.dem = circ.detector_error_model()
        chk, obs, priors, col_ids = dem_to_check_matrices(self.dem, return_col_dict=True)
        self.H = chk.tocsr()                 # checks x faults
        self.Hc = chk.tocsc()
        self.L = obs.tocsr()                 # observables x faults
        self.Ld = obs.toarray().astype(np.int64)
        self.priors = np.asarray(priors, dtype=float)
        self.w = np.log((1 - self.priors) / self.priors)   # cost of each fault
        self.m, self.n = self.H.shape
        self.k = self.Ld.shape[0]
        self._pow = 1 << np.arange(self.k, dtype=np.int64)
        # map each error instruction of the DEM (the sampler's order) to a column
        self.dem_to_col = []
        for inst in self.dem.flattened():
            if inst.type != "error":
                continue
            dets = sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
            obsv = sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id())
            key = " ".join([f"D{s}" for s in dets] + [f"L{s}" for s in obsv])
            self.dem_to_col.append(col_ids[key])
        self.dem_to_col = np.array(self.dem_to_col)

    # -- decoders ---------------------------------------------------------
    def new_bp(self, max_iter=None, priors=None):
        """The repository's min-sum BP with the same settings as mybp.FullBP."""
        from myldpc.bp_decoder import BpDecoder
        return BpDecoder(self.H, error_channel=self.priors if priors is None else priors,
                         max_iter=self.cfg["max_iter"] if max_iter is None else max_iter,
                         bp_method="ms", ms_scaling_factor=0,
                         schedule=self.cfg["scheduling"])

    # -- helpers on answers (index arrays or 0/1 vectors) -------------------
    def vec(self, idx):
        v = np.zeros(self.n, dtype=np.uint8)
        v[np.asarray(idx, dtype=np.int64)] ^= 1
        return v

    def cls_of(self, idx):
        """Logical class of the answer given as fault indices."""
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            return 0
        return int((self.Ld[:, idx].sum(axis=1) % 2) @ self._pow)

    def cost_of(self, idx):
        return float(self.w[np.asarray(idx, dtype=np.int64)].sum())

    def syndrome_of(self, idx):
        """Syndrome (uint8 vector) produced by the faults idx."""
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            return np.zeros(self.m, dtype=np.uint8)
        return np.asarray(self.Hc[:, idx].sum(axis=1) % 2, dtype=np.uint8).ravel()

    # -- sampling -----------------------------------------------------------
    def sample(self, shots, seed):
        """Returns (dets, true_class, true_faults).

        dets          uint8 array shots x checks
        true_class    int array, the class of the true error
        true_faults   list of index arrays: faults that really happened, as
                      columns (two merged mechanisms firing together cancel)
        """
        dets, obs_flips, errs = self.dem.compile_sampler(seed=seed).sample(
            shots=shots, return_errors=True)
        true_class = obs_flips.astype(np.int64) @ self._pow
        faults = []
        for i in range(shots):
            cols = self.dem_to_col[np.flatnonzero(errs[i])]
            if len(cols):
                u, c = np.unique(cols, return_counts=True)
                cols = u[c % 2 == 1]
            faults.append(cols.astype(np.int32))
        return dets.astype(np.uint8), true_class, faults


def trial_sets(P, osc, shot_seed):
    """BP-SF's flip sets for one shot (same rule as mybp.FullBP.trials),
    with the random choices fixed by shot_seed so any shot can be redone."""
    from mybp import sample_n_choose_k
    cfg = P.cfg
    cands = np.argsort(osc)[-cfg["topk"]:]
    state = random.getstate()
    random.seed(int(shot_seed))
    sets = []
    for w in range(cfg["w_min"], cfg["w_max"] + 1):
        sets.extend(sample_n_choose_k(cands, w, cfg["n_sample"]))
    random.setstate(state)
    return cands, [tuple(int(x) for x in s) for s in sets]


def run_retry(P, bp, syndrome, pos):
    """One BP-SF retry: assume the faults pos happened, decode the rest.
    Returns (ok, steps, answer as fault indices or None)."""
    pos = np.asarray(pos, dtype=np.int64)
    out, steps, ok = run_bp(bp, np.remainder(syndrome + P.syndrome_of(pos), 2))
    if not ok:
        return False, steps, None
    out = out.copy()
    out[pos] = 1 - out[pos]
    return True, max(steps, 1), np.flatnonzero(out).astype(np.int32)


def shot_seed(seed, gid):
    return int(1_000_003 * int(seed) + int(gid))


def _worker(job):
    code, p, shots, seed, offset, max_iter = job[:6]
    lean = len(job) > 6 and bool(job[6])
    P = Problem(code, p, max_iter=max_iter)
    bp, bpt = P.new_bp(), P.new_bp()
    dets, true_class, faults = P.sample(shots, seed)
    rec = dict(dets=np.packbits(dets, axis=1), true_cls=true_class, true_err=faults,
               true_cost=np.array([P.cost_of(f) for f in faults]),
               ok1=np.zeros(shots, bool), t1=np.zeros(shots, np.int32),
               sol1=[None] * shots, cls1=np.full(shots, -1, np.int64),
               cost1=np.zeros(shots), hard={})
    for i in range(shots):
        out, t1, ok1 = run_bp(bp, dets[i])
        rec["ok1"][i], rec["t1"][i] = ok1, t1
        if ok1:
            idx = np.flatnonzero(out).astype(np.int32)
            rec["sol1"][i], rec["cls1"][i], rec["cost1"][i] = idx, P.cls_of(idx), P.cost_of(idx)
            continue
        osc = np.array(bp.oscillation_counts)
        gid = offset + i
        cands, sets = trial_sets(P, osc, shot_seed(seed, gid))
        trials = []
        for pos in sets:
            ok, steps, idx = run_retry(P, bpt, dets[i], pos)
            trials.append(dict(pos=pos, ok=ok, steps=steps, sol=idx,
                               cls=P.cls_of(idx) if ok else -1,
                               cost=P.cost_of(idx) if ok else np.inf))
            if lean and ok:            # lean record: stop at the first converged retry
                break
        rec["hard"][gid] = dict(cands=cands.astype(np.int32),
                                osc=osc[cands].astype(np.int32), trials=trials)
    return rec


class Records:
    """BP-SF's full record for a batch of shots. Shot ids run 0..shots-1.

    Per shot (arrays indexed by shot id):
      true_cls   class of the true error          true_err  its fault indices
      true_cost  cost of the true error
      ok1, t1    first attempt converged? / steps it used
      sol1, cls1, cost1   first attempt's answer (only if ok1)
    Hard shots (first attempt failed): self.hard[shot] is a dict with
      cands   the top-K most oscillating faults (ascending oscillation)
      osc     their oscillation counts
      trials  list, one dict per retry in BP-SF's order:
              pos (flipped faults), ok, steps, sol (fault indices), cls, cost
    Failure flags of three ways to pick the answer (True = logical failure):
      fail_serial    first converged retry in list order (the repository's rule)
      fail_fastest   retry that converges in fewest steps (parallel hardware)
      fail_mincost   lowest-cost converged retry
      fail_oracle    a perfect picker: fails only if no converged answer is
                     in the right class (uses the truth; a bound, not a decoder)
    """

    LEAN_NOTE = ("this is a LEAN record: every hard shot was stopped at its first "
                 "converged retry, which is exactly the answer the repository's BP-SF "
                 "returns. fail_serial, the first attempts and the set of no-answer "
                 "shots (all retries failed) are exact; %s is not available. "
                 "Compare against fail_serial only.")

    def __getattr__(self, name):
        if name in ("fail_fastest", "fail_mincost", "fail_oracle"):
            raise AttributeError(self.LEAN_NOTE % name)
        raise AttributeError(name)

    def __init__(self, parts, meta):
        self.meta = meta
        self.lean = bool(meta.get("lean", False))
        self.shots = meta["shots"]
        cat = lambda k: np.concatenate([p[k] for p in parts])
        self._dets = np.concatenate([p["dets"] for p in parts])
        self.true_cls, self.true_cost = cat("true_cls"), cat("true_cost")
        self.ok1, self.t1, self.cls1, self.cost1 = cat("ok1"), cat("t1"), cat("cls1"), cat("cost1")
        self.true_err = [f for p in parts for f in p["true_err"]]
        self.sol1 = [s for p in parts for s in p["sol1"]]
        self.hard = {}
        for p in parts:
            self.hard.update(p["hard"])
        self.hard_ids = np.array(sorted(self.hard), dtype=np.int64)
        self._flags()

    def syndrome(self, i, m):
        """Syndrome of shot i as a uint8 vector of length m (= P.m)."""
        return np.unpackbits(self._dets[i])[:m]

    def seed_of(self, gid):
        """Seed to pass to trial_sets(P, osc, seed) to redo shot gid's flip sets."""
        for n, seed, off in self.meta["jobs"]:
            if off <= gid < off + n:
                return shot_seed(seed, gid)
        raise KeyError(gid)

    def answer(self, gid, rule="serial"):
        """BP-SF's answer for a shot under a picking rule: 'serial' (the
        repository's rule), 'fastest' or 'mincost'. Returns (fault indices,
        class, cost) or None when nothing converged. Uses no truth."""
        if self.ok1[gid]:
            return self.sol1[gid], int(self.cls1[gid]), float(self.cost1[gid])
        if self.lean and rule != "serial":
            raise RuntimeError(self.LEAN_NOTE % f"the '{rule}' rule")
        conv = [t for t in self.hard[gid]["trials"] if t["ok"]]
        if not conv:
            return None
        t = (conv[0] if rule == "serial" else
             min(conv, key=lambda t: t["steps"]) if rule == "fastest" else
             min(conv, key=lambda t: t["cost"]))
        return t["sol"], int(t["cls"]), float(t["cost"])

    def work(self):
        """BP-SF's own work on this batch, averaged over ALL shots.
        runs   BP runs per shot when every retry is run (parallel hardware)
        steps  BP steps per shot summed over those runs
        wait   steps until the answer is ready on parallel hardware:
               first attempt, plus the fastest converged retry on hard shots
        """
        if self.lean:
            raise RuntimeError(self.LEAN_NOTE % "the work of a full BP-SF run")
        runs = np.ones(self.shots)
        steps = self.t1.astype(float).copy()
        wait = self.t1.astype(float).copy()
        for gid, h in self.hard.items():
            runs[gid] += len(h["trials"])
            st = [t["steps"] for t in h["trials"]]
            steps[gid] += sum(st)
            conv = [t["steps"] for t in h["trials"] if t["ok"]]
            wait[gid] += min(conv) if conv else self.meta["max_iter"]
        return dict(runs=float(runs.mean()), steps=float(steps.mean()),
                    wait_mean=float(wait.mean()),
                    wait_p99=float(np.percentile(wait, 99)),
                    wait_p999=float(np.percentile(wait, 99.9)))

    def _flags(self):
        n = self.shots
        easy_fail = self.ok1 & (self.cls1 != self.true_cls)
        if self.lean:
            self.fail_serial = easy_fail.copy()
            for gid, h in self.hard.items():
                last = h["trials"][-1]
                self.fail_serial[gid] = (not last["ok"]) or last["cls"] != self.true_cls[gid]
            return
        self.fail_serial, self.fail_fastest, self.fail_mincost = (easy_fail.copy() for _ in range(3))
        self.fail_oracle = easy_fail.copy()
        for gid, h in self.hard.items():
            conv = [t for t in h["trials"] if t["ok"]]
            true = self.true_cls[gid]
            if not conv:
                for f in (self.fail_serial, self.fail_fastest, self.fail_mincost, self.fail_oracle):
                    f[gid] = True
                continue
            self.fail_serial[gid] = conv[0]["cls"] != true
            self.fail_fastest[gid] = min(conv, key=lambda t: t["steps"])["cls"] != true
            self.fail_mincost[gid] = min(conv, key=lambda t: t["cost"])["cls"] != true
            self.fail_oracle[gid] = all(t["cls"] != true for t in conv)


def records(code, p, shots=20000, seed=1, max_iter=100, procs=4, verbose=True, lean=False):
    """Load (or build once and cache) BP-SF's full record. Deterministic.

    lean=True (only matters when the set is built) stops every hard shot at
    its first converged retry: about 7x faster to build. A lean record has
    R.lean == True; its fail_serial, first attempts and no-answer shots are
    exact, the other picking rules and work() are not available."""
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"lab_{code}_p{p}_n{shots}_s{seed}_i{max_iter}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            parts, meta = pickle.load(f)
        if verbose and meta.get("lean"):
            print("NOTE:", Records.LEAN_NOTE % "any other picking rule or work()")
        return Records(parts, meta)
    lock = path + ".building"
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:            # someone else is building it: wait
        while not os.path.exists(path):
            time.sleep(5)
        return records(code, p, shots, seed, max_iter, procs, verbose, lean)
    import multiprocessing as mp
    start = time.time()
    k = min(procs, shots)
    share = [shots // k + (i < shots % k) for i in range(k)]
    jobs, off = [], 0
    for i, s in enumerate(share):
        jobs.append((code, p, s, seed * 1000 + i, off, max_iter, bool(lean)))
        off += s
    try:
        with mp.Pool(k) as pool:
            parts = pool.map(_worker, jobs)
    except BaseException:
        os.remove(lock)                # do not leave others waiting for a failed build
        raise
    meta = dict(code=code, p=p, shots=shots, seed=seed, max_iter=max_iter, lean=bool(lean),
                jobs=[(j[2], j[3], j[4]) for j in jobs], wall=time.time() - start)
    with open(path + ".tmp", "wb") as f:
        pickle.dump((parts, meta), f, protocol=4)
    os.replace(path + ".tmp", path)
    os.remove(lock)
    if verbose:
        print(f"built {path} in {meta['wall']:.0f} s")
    return Records(parts, meta)


def per_round(fails, shots, d):
    return 1 - (1 - fails / shots) ** (1 / d)


def mcnemar(fixed, broken):
    """Exact two-sided p-value that 'fixed' and 'broken' differ by chance."""
    from scipy.stats import binomtest
    n = fixed + broken
    return 1.0 if n == 0 else float(binomtest(min(fixed, broken), n, 0.5).pvalue)


def compare(new_fail, base_fail, d, label="new", base_label="base", quiet=False):
    """Paired comparison on the same shots. Flags: True = logical failure."""
    new_fail, base_fail = np.asarray(new_fail, bool), np.asarray(base_fail, bool)
    shots = len(base_fail)
    fixed = int((base_fail & ~new_fail).sum())
    broken = int((~base_fail & new_fail).sum())
    a, b = int(new_fail.sum()), int(base_fail.sum())
    res = dict(label=label, shots=shots, new=a, base=b, fixed=fixed, broken=broken,
               p_value=mcnemar(fixed, broken),
               ler_new=per_round(a, shots, d), ler_base=per_round(b, shots, d),
               change=(a - b) / b if b else float("nan"))
    if not quiet:
        print(f"{label:<34} {a:>6} failures vs {base_label} {b:>6}  "
              f"({100 * res['change']:+.1f}%)  fixed {fixed}, broken {broken}, "
              f"p = {res['p_value']:.3g}")
    return res
