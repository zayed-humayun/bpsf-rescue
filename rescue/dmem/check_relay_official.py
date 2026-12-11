"""Check of my Relay-BP re-build against IBM's official code (the relay-bp package).

    pip install relay-bp        (tested with version 0.3.0)

    python rescue/dmem/check_relay_official.py exact CODE P SHOTS SEED
        Both decoders get the same shots AND the same memory strengths for every
        leg, so they should do exactly the same thing. Compared per shot: found
        an answer or not, the answer itself, and the total number of BP steps.

    python rescue/dmem/check_relay_official.py stats CODE P SHOTS SEED PROCS
        The official decoder with its own random memory strengths, on the shots
        of an earlier run_compare.py run (SEED as there: "f13" or "1"), scored
        next to the re-build's saved results on the same shots.

Settings as in the paper: first leg 80 steps with strength 0.125, later legs 60
steps; 301 legs when the first answer is returned, 601 legs for cheapest of 5.
"""
import sys, time, pickle, os
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "rescue/dmem")
import lab            # noqa: E402
import newsf          # noqa: E402
import relay_bp       # noqa: E402

T0, TR = 80, 60


def official(P, S, legs, alpha, gammas=None, seed=0):
    """alpha: None = no scaling, 0.0 = the 1-2^-t ramp (the package's convention)."""
    lo, hi = newsf.RELAY_RANGE.get(P.code, newsf.RELAY_RANGE["144"])
    kw = dict(explicit_gammas=gammas) if gammas is not None else dict(seed=seed)
    return relay_bp.RelayDecoderF64(
        P.H.astype(np.uint8), error_priors=P.priors, alpha=alpha, gamma0=newsf.G0,
        pre_iter=T0, num_sets=legs - 1, set_max_iter=TR, gamma_dist_interval=(lo, hi),
        stop_nconv=S, **kw)


def seq_cost(w, x):
    c = 0.0
    for i in np.flatnonzero(x):
        c += float(w[i])
    return c


def exact(code, p, n, seed):
    P = lab.Problem(code, p)
    D = newsf.Dec(P)
    N = P.n
    dets, true_class, _ = P.sample(n, seed)
    dets = np.asarray(dets, dtype=np.uint8)
    lo, hi = newsf.RELAY_RANGE.get(code, newsf.RELAY_RANGE["144"])
    print(f"{code} code, p={p}, {n} shots (seed {seed}); matrix {P.H.shape}")

    # 1. one plain memory-BP run (the first leg): beliefs after it
    for alpha_o, alpha_m, name in ((None, 1.0, "no scaling"), (0.0, -1.0, "scaling 1-2^-t")):
        bp = relay_bp.MinSumBPDecoderF64(P.H.astype(np.uint8), error_priors=P.priors, max_iter=T0,
                                         alpha=alpha_o, gamma0=newsf.G0)
        for ibm in (True, False):
            same = conv = 0
            worst = 0.0
            for g in range(n):
                r = bp.decode_detailed(dets[g])
                ok, st, guess, out, _ = D.eng.run(dets[g], T0, gamma=np.full(N, newsf.G0), alpha=alpha_m, ibm=ibm)
                conv += bool(r.success)
                if bool(r.success) == bool(ok) and r.iterations == st and np.array_equal(np.asarray(r.decoding), guess):
                    same += 1
                worst = max(worst, float(np.max(np.abs(np.asarray(r.posterior_ratios) - out))))
            print(f"  first leg alone, {name}, re-build with {'IBM arithmetic order' if ibm else 'its own arithmetic order'}: "
                  f"identical on {same}/{n} shots (converged {conv}); largest difference between the final beliefs {worst:.1e}")

    # 2. the whole relay with the same memory strengths in both
    for S, legs in ((1, 301), (5, 601)):
        G = np.random.default_rng([seed, 99, S]).uniform(lo, hi, size=(legs, N))
        for alpha_o, alpha_m, name, ibm in ((None, 1.0, "no scaling", True), (0.0, -1.0, "scaling 1-2^-t", True),
                                            (None, 1.0, "no scaling", False), (0.0, -1.0, "scaling 1-2^-t", False)):
            dec = official(P, S, legs, alpha_o, gammas=G)
            t0 = time.time()
            res = [dec.decode_detailed(dets[g]) for g in range(n)]
            t_off = time.time() - t0
            same = same_ans = both = hard = late = 0
            fo = fm = 0
            t0 = time.time()
            for g in range(n):
                r = res[g]
                sols, steps, used = D.relay(dets[g], None, S=S, legs=legs, alpha=alpha_m, gammas=G, ibm=ibm)
                mine = None
                if sols:
                    # ibm: add the costs up one by one, as the package does, so that two
                    # answers of equal cost are told apart (or not) in the same way
                    costs = [seq_cost(P.w, x) if ibm else D.cost(x) for _, x in sols]
                    mine = sols[int(np.argmin(costs))][1]
                off = np.asarray(r.decoding, dtype=np.uint8) if r.success else None
                fo += (off is None) or (P.cls_of(np.flatnonzero(off)) != true_class[g])
                fm += (mine is None) or (D.cls(mine) != true_class[g])
                if used > 1:
                    hard += 1
                a = (off is None) == (mine is None) and (off is None or np.array_equal(off, mine))
                same_ans += a
                if a and r.iterations == steps:
                    same += 1
                elif used > 1:
                    late += 1
            t_me = time.time() - t0
            print(f"  whole relay, S={S}, {legs} legs, {name}, re-build with {'IBM arithmetic order' if ibm else 'its own arithmetic order'}: "
                  f"same answer on {same_ans}/{n} shots, "
                  f"same answer and same step count on {same}/{n}; shots needing more than one leg {hard} "
                  f"(differences among them {late}); failures official {fo}, re-build {fm}; "
                  f"time official {t_off:.0f} s, re-build {t_me:.0f} s")


def _init(code, p):
    global _P, _DEC
    _P = lab.Problem(code, p)
    _DEC = {}


def _work(job):
    g, sbits = job
    P = _P
    s = np.unpackbits(sbits)[:P.m].astype(np.uint8)
    res = dict(gid=g)
    for S, legs in ((1, 301), (5, 601)):
        for alpha, name in ((None, "relay"), (0.0, "relay_ad")):
            key = (S, name)
            if key not in _DEC:
                _DEC[key] = official(P, S, legs, alpha)
            r = _DEC[key].decode_detailed(s)
            cls = P.cls_of(np.flatnonzero(np.asarray(r.decoding))) if r.success else -1
            res[key] = (cls, int(r.iterations))
    return res


def stats(code, p, shots, seed_arg, procs):
    from multiprocessing import Pool
    fresh = seed_arg.startswith("f")
    seed = int(seed_arg.lstrip("f"))
    if fresh:
        P = lab.Problem(code, p)
        dets, true_class, _ = P.sample(shots, seed)
        truth = np.asarray(true_class)
        jobs = [(g, np.packbits(dets[g])) for g in range(shots)]
        del P
    else:
        R = lab.records(code, p, shots=shots, seed=seed, procs=procs, verbose=False, lean=True)
        truth = np.asarray(R.true_cls[:shots])
        jobs = [(g, R._dets[g]) for g in range(shots)]
    t0 = time.time()
    out = [None] * shots
    with Pool(procs, initializer=_init, initargs=(code, p)) as pool:
        for r in pool.imap_unordered(_work, jobs, chunksize=16):
            out[r["gid"]] = r
    print(f"{code} code, p={p}, {shots} shots ({'fresh shots, ' if fresh else ''}seed {seed}), "
          f"official relay-bp {getattr(relay_bp, '__version__', '0.3.0')}, {time.time()-t0:.0f} s on {procs} processes")
    # the re-build's saved results on the same shots, if there
    mine = None
    stem = f"rescue/dmem/out/shots_{code}_p{p}_n{shots}_s{'f' if fresh else ''}{seed}"
    for suffix in ("_all", "", "_relay"):
        if os.path.exists(stem + suffix + ".pkl"):
            d = pickle.load(open(stem + suffix + ".pkl", "rb"))
            if d["out"][0] is not None and "relay" in d["out"][0] and np.array_equal(d["truth"], truth):
                mine = d["out"]
                break
    # the very first run (144, seed 1) stored one variant only: scaling 1-2^-t, at most 301 legs
    first_run = mine is not None and "relay_ad" not in mine[0]
    for name, label in (("relay", "no scaling"), ("relay_ad", "scaling 1-2^-t")):
        for S, legs, key in ((1, 301, "cls1"), (5, 601, "cls5")):
            off_fail = np.array([out[g][(S, name)][0] != truth[g] for g in range(shots)])
            noans = sum(out[g][(S, name)][0] == -1 for g in range(shots))
            steps = np.mean([out[g][(S, name)][1] for g in range(shots)])
            line = (f"  {label}, {'first answer' if S == 1 else 'cheapest of 5'}, {legs} legs: "
                    f"official {int(off_fail.sum())} failures [no answer {noans}; mean steps {steps:.0f}]")
            mkey = "relay" if first_run else name
            if mine is not None and (name == "relay_ad" if first_run else name in mine[0]):
                if S == 1:   # the re-build's run had up to 601 legs; the first answer counts if found within 301
                    my_fail = np.array([not (mine[g][mkey]["leg1"] != -1 and mine[g][mkey]["leg1"] < 301
                                             and mine[g][mkey]["cls1"] == truth[g]) for g in range(shots)])
                else:
                    my_fail = np.array([mine[g][mkey]["cls5"] != truth[g] for g in range(shots)])
                    if first_run:
                        line += " | (re-build's run had 301 legs here)"
                line += (f" | re-build {int(my_fail.sum())} failures | both fail {int((off_fail & my_fail).sum())}, "
                         f"only official {int((off_fail & ~my_fail).sum())}, only re-build {int((~off_fail & my_fail).sum())}")
            print(line)


if __name__ == "__main__":
    mode, code, p, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    if mode == "exact":
        exact(code, p, n, int(sys.argv[5]))
    else:
        stats(code, p, n, sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 2)
