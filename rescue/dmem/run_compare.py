"""Relay-BP, the original and the newer BP-SF, both rescues and the controls,
on the shots of a lab record (so the repository's BP-SF result on the very same
shots is known too) or on fresh shots.

usage: python rescue/dmem/run_compare.py CODE P SHOTS SEED PROCS [MAXSHOTS] [relay|new|both|orig|all]
       SEED "f7" samples fresh shots with seed 7 instead of using a lab record

Workers get (shot id, syndrome, seed) only.  The true class is used in this
main process alone, to score.
"""
import sys, time, pickle, os
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, ".")
sys.path.insert(0, "rescue/dmem")
import lab  # noqa: E402

EXTRA_WAVES = 5          # control for the newer BP-SF
EXTRA_WAVES_ORIG = 3     # control for the original BP-SF (300 runs = rescue A's largest budget)
_D = None
_CFG = None


def _init(code, p, what):
    global _D, _CFG
    import newsf
    P = lab.Problem(code, p)
    _D = newsf.Dec(P)
    _CFG = dict(M=P.H.shape[0], N=P.H.shape[1], what=what)


def _work(job):
    gid, sbits, seed = job
    D, M, N = _D, _CFG["M"], _CFG["N"]
    s = np.unpackbits(sbits)[:M].astype(np.uint8)
    res = dict(gid=gid)
    if _CFG["what"] in ("relay", "both", "all"):
        # two variants of the message scaling; the better one is the baseline
        for name, alpha in (("relay", 1.0), ("relay_ad", -1.0)):
            sols, steps, legs = D.relay(s, np.random.default_rng([seed, 2]), alpha=alpha)
            r = dict(n=len(sols), steps=steps, legs=legs, cls1=-1, leg1=-1, cls5=-1, steps1=-1)
            if sols:
                r["cls1"], r["leg1"] = D.cls(sols[0][1]), sols[0][0]
                costs = [D.cost(g) for _, g in sols]
                r["cls5"] = D.cls(sols[int(np.argmin(costs))][1])
            res[name] = r
    if _CFG["what"] in ("new", "both", "all"):
        ok, st, g0, out0, osc = D.first_attempt(s)
        r = dict(steps1=st, steps_retry=0)
        if ok:
            r.update(stage=0, cls=D.cls(g0))
        else:
            rng = np.random.default_rng([seed, 1])
            ans, k, failed, steps = D.retries(s, osc, out0, seed, rng)
            r["steps_retry"] = steps
            if ans is not None:
                r.update(stage=k + 1, cls=D.cls(ans))
            else:
                r.update(stage=-1, cls=-1)
                guesses = [g0] + failed
                # rescue A
                best, nfin, fsteps, per_round = D.finish(s, guesses)
                a = dict(cls=-1, cost=None, nfin=nfin, steps=fsteps, per_round=per_round,
                         nguess=len(guesses))
                if best is not None:
                    a["cls"], a["cost"] = D.cls(best), D.cost(best)
                r["A"] = a
                # rescue B (votes) and its control (same solve, belief order only)
                votes = np.sum(np.asarray(guesses, dtype=np.int32), axis=0)
                t0 = time.time()
                sol = D.solve(s, votes, out0)
                tb = time.time() - t0
                solc = D.solve(s, np.zeros(N, dtype=np.int64), out0)
                for name, so in (("B", sol), ("Bctl", solc)):
                    b = dict(plain=-1, singles=-1, cost=None)
                    if so is not None:
                        b["plain"], b["singles"] = D.cls(so["plain"]), D.cls(so["singles"])
                        b["cost"] = D.cost(so["singles"])
                    r[name] = b
                r["B"]["seconds"] = tb
                # control: more waves of ordinary retries
                wv = dict(wave=-1, cls=-1, steps=0)
                for wave in range(1, EXTRA_WAVES + 1):
                    ans2, _, _, st2 = D.retries(s, osc, out0, seed + 7919 * wave, rng)
                    wv["steps"] += st2
                    if ans2 is not None:
                        wv.update(wave=wave, cls=D.cls(ans2))
                        break
                r["waves"] = wv
        res["new"] = r
    if _CFG["what"] in ("orig", "all"):
        # the original BP-SF with the code's own plain BP (serial + random order on 288)
        ctx = [seed, 0]
        ok, st, g0, out0, osc = D.plain(s, 100, ctx, count_osc=True)
        r = dict(steps1=st, steps_retry=0)
        if ok:
            r.update(stage=0, cls=D.cls(g0))
        else:
            ans, k, failed, steps = D.retries_plain(s, osc, seed, ctx)
            r["steps_retry"] = steps
            if ans is not None:
                r.update(stage=k + 1, cls=D.cls(ans))
            else:
                r.update(stage=-1, cls=-1)
                guesses = [g0] + failed
                best, nfin, fsteps, per_round = D.finish(
                    s, guesses, bp=lambda q: D.plain(q, 100, ctx))
                a = dict(cls=-1, cost=None, nfin=nfin, steps=fsteps, per_round=per_round,
                         nguess=len(guesses))
                if best is not None:
                    a["cls"], a["cost"] = D.cls(best), D.cost(best)
                r["A"] = a
                votes = np.sum(np.asarray(guesses, dtype=np.int32), axis=0)
                t0 = time.time()
                sol = D.solve(s, votes, out0)
                tb = time.time() - t0
                solc = D.solve(s, np.zeros(N, dtype=np.int64), out0)
                for name, so in (("B", sol), ("Bctl", solc)):
                    b = dict(plain=-1, singles=-1, cost=None)
                    if so is not None:
                        b["plain"], b["singles"] = D.cls(so["plain"]), D.cls(so["singles"])
                        b["cost"] = D.cost(so["singles"])
                    r[name] = b
                r["B"]["seconds"] = tb
                wv = dict(wave=-1, cls=-1, steps=0)
                for wave in range(1, EXTRA_WAVES_ORIG + 1):
                    ans2, _, _, st2 = D.retries_plain(s, osc, seed + 7919 * wave, ctx)
                    wv["steps"] += st2
                    if ans2 is not None:
                        wv.update(wave=wave, cls=D.cls(ans2))
                        break
                r["waves"] = wv
        res["orig"] = r
    return res


def main():
    code, p, shots, procs = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[5])
    fresh = sys.argv[4].startswith("f")     # SEED "f7": sample new shots with seed 7, no lab record
    seed = int(sys.argv[4].lstrip("f"))
    maxn = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    what = sys.argv[7] if len(sys.argv) > 7 else "both"
    n = shots if maxn <= 0 else min(maxn, shots)
    if fresh:
        R = None
        P = lab.Problem(code, p)
        dets, true_class, _ = P.sample(n, seed)
        truth = np.asarray(true_class)
        jobs = [(g, np.packbits(dets[g]), lab.shot_seed(seed, g)) for g in range(n)]
        del P
    else:
        R = lab.records(code, p, shots=shots, seed=seed, procs=procs, verbose=False, lean=True)
        truth = np.asarray(R.true_cls[:n])
        jobs = [(g, R._dets[g], R.seed_of(g)) for g in range(n)]
    t0 = time.time()
    out = [None] * n
    with Pool(procs, initializer=_init, initargs=(code, p, what)) as pool:
        for k, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=8)):
            out[r["gid"]] = r
            if (k + 1) % max(1, n // 10) == 0:
                print(f"  {k+1}/{n} shots, {time.time()-t0:.0f} s", flush=True)
    secs = time.time() - t0
    tag = f"{code}_p{p}_n{n}_s{'f' if fresh else ''}{seed}" + ("" if what == "both" else f"_{what}")
    os.makedirs("rescue/dmem/out", exist_ok=True)
    with open(f"rescue/dmem/out/shots_{tag}.pkl", "wb") as f:
        pickle.dump(dict(out=out, truth=truth, code=code, p=p, n=n, seed=seed), f)

    print(f"\n{code} code, p={p}, {n} shots ({'fresh shots, ' if fresh else ''}seed {seed}), "
          f"{secs:.0f} s on {procs} processes")
    if R is not None:
        orig = np.asarray(R.fail_serial[:n], dtype=bool)
        print(f"  repository BP-SF (first converged retry)      : {int(orig.sum())} failures")
    if what in ("relay", "both", "all"):
        for name, label in (("relay", "no scaling"), ("relay_ad", "scaling 1-2^-t")):
            # S=1 as published: at most 301 legs (legs 0..300)
            r1 = np.array([(o[name]["cls1"] != truth[i]) or not (0 <= o[name]["leg1"] <= 300)
                           for i, o in enumerate(out)])
            r5 = np.array([o[name]["cls5"] != truth[i] for i, o in enumerate(out)])
            none = sum(o[name]["n"] == 0 for o in out)
            steps = np.mean([o[name]["steps"] for o in out])
            print(f"  Relay-BP ({label}), first answer, 301 legs      : {int(r1.sum())} failures")
            print(f"  Relay-BP ({label}), cheapest of 5, 601 legs     : {int(r5.sum())} failures"
                  f"   [no answer at all: {none}; mean steps per shot {steps:.0f}]")
    def report_sf(key, label, nwaves):
        new = [o[key] for o in out]
        nf = np.array([x["cls"] != truth[i] for i, x in enumerate(new)])
        na = [i for i, x in enumerate(new) if x["stage"] == -1]
        hard = sum(x["stage"] != 0 for x in new)
        wrong_ans = int(nf.sum()) - len(na)
        print(f"  {label:<46}: {int(nf.sum())} failures"
              f"   [hard shots {hard}; no answer {len(na)}; wrong answers {wrong_ans}]")

        def with_rescue(get):
            f = nf.copy()
            right = 0
            for i in na:
                c = get(new[i])
                f[i] = (c != truth[i])
                right += (c == truth[i])
            return int(f.sum()), right

        def cheapest(x):
            a, b = x["A"], x["B"]
            if a["cost"] is None:
                return b["singles"]
            if b["cost"] is None:
                return a["cls"]
            return a["cls"] if a["cost"] <= b["cost"] else b["singles"]

        rows = [
            ("+ rescue A (finish, 3 rounds)", lambda x: x["A"]["cls"]),
            ("+ rescue B (vote solve + singles)", lambda x: x["B"]["singles"]),
            ("+ cheapest of A and B", cheapest),
            ("control: vote solve, no singles", lambda x: x["B"]["plain"]),
            ("control: same solve, belief order", lambda x: x["Bctl"]["singles"]),
            ("control: 1 more wave of retries", lambda x: x["waves"]["cls"] if x["waves"]["wave"] == 1 else -1),
            ("control: 2 more waves", lambda x: x["waves"]["cls"] if 1 <= x["waves"]["wave"] <= 2 else -1),
            (f"control: {nwaves} more waves", lambda x: x["waves"]["cls"]),
        ]
        for name, get in rows:
            tot, right = with_rescue(get)
            print(f"    {name:<42}: {tot} failures   [{right} of {len(na)} no-answer shots put right]")
        if na:
            ans = sum(new[i]["A"]["cls"] != -1 for i in na)
            st = np.mean([new[i]["A"]["steps"] for i in na])
            ws = np.mean([new[i]["waves"]["steps"] for i in na])
            sb = np.mean([new[i]["B"]["seconds"] for i in na])
            print(f"    rescue A answered {ans} of {len(na)}; mean extra steps per no-answer shot {st:.0f} "
                  f"(the {nwaves} extra waves: {ws:.0f}); rescue B solve {sb:.2f} s")

    if what in ("orig", "all"):
        report_sf("orig", "original BP-SF, my port (the code's own BP)", EXTRA_WAVES_ORIG)
    if what in ("new", "both", "all"):
        report_sf("new", "newer BP-SF (memory-BP retries)", EXTRA_WAVES)


if __name__ == "__main__":
    main()
