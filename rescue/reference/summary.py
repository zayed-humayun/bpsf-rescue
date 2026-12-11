"""Reference lane: score everything on the same shots and print one table.

    python rescue/reference/summary.py CODE        (108 or 144; p = 0.003, seed 1)

Reads the outputs of bposd.py, more_effort.py and milp_try.py in
rescue/reference/out/ and compares every reference decoder, shot by shot, with
the recorded BP-SF (repository rule = R.fail_serial). The truth is used here,
and only here, to score.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import glob
import pickle
import sys

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/reference")
import lab  # noqa: E402
import refcfg  # noqa: E402

code = sys.argv[1]
p, shots, seed, OUT = refcfg.cfg(code)
P = lab.Problem(code, p)
R = lab.records(code, p, shots=shots, seed=seed)
N, d, true = R.shots, P.d, R.true_cls
noans = np.array([g for g in R.hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])])
is_noans = np.zeros(N, bool)
is_noans[noans] = True
LEAN = bool(getattr(R, "lean", False))   # lean record: only the repository rule is known
W = dict(runs=float("nan"), steps=float("nan")) if LEAN else R.work()
FAIL_MIN = None if LEAN else R.fail_mincost
rows = []      # (name, fail flags or None, runs/shot, steps/shot, note)


def add(name, fail, runs=None, steps=None, note=""):
    rows.append((name, None if fail is None else np.asarray(fail, bool), runs, steps, note))


print(f"=== [[{code}]] p={p}, {N} shots, seed {seed}: {len(R.hard_ids)} hard shots, {len(noans)} no-answer shots ===")
print("recorded BP-SF work per shot:", {k: round(v, 2) for k, v in W.items()})
easy_fail = R.ok1 & (R.cls1 != true)
add("plain BP, 100 steps (first attempt only)", ~R.ok1 | easy_fail, 1.0, float(R.t1.mean()))
add("BP-SF, repository rule (first converged retry) = BASELINE", R.fail_serial, W["runs"], W["steps"])
if not LEAN:
    add("BP-SF, lowest-cost converged retry", R.fail_mincost, W["runs"], W["steps"])
    add("BP-SF, perfect picker (bound, uses truth)", R.fail_oracle, W["runs"], W["steps"])

# ---------------------------------------------------------------- BP-OSD
def load_bposd(max_iter, mode):
    files = sorted(glob.glob(f"{OUT}/bposd_{code}_i{max_iter}_{mode}_?of?.npz"))
    if not files:
        return None
    z = [np.load(f) for f in files]
    return {k: np.concatenate([x[k] for x in z]) for k in z[0].files}


B = load_bposd(1000, "all")
if B is not None and len(B["ids"]) == N:
    o = np.argsort(B["ids"])
    B = {k: v[o] for k, v in B.items()}
    assert np.array_equal(B["ids"], np.arange(N))
    # the ldpc package's BP must reproduce the repository's BP on the first 100 steps
    conv100 = B["conv"] & (B["iters"] <= 100)
    print(f"\nBP1000+OSD (ldpc package), all {N} shots: check against the repository's BP:")
    print(f"  shots converging within 100 steps: ldpc {int(conv100.sum())}, record {int(R.ok1.sum())}, "
          f"same set: {bool(np.array_equal(conv100, R.ok1))}; same step count on them: "
          f"{bool(np.array_equal(B['iters'][R.ok1], R.t1[R.ok1]))}; identical answer on them: "
          f"{int(B['same1'][R.ok1].sum())} of {int(R.ok1.sum())}")
    nc = ~B["conv"]
    print(f"  BP converged within 1000 steps on {int(B['conv'].sum())} shots; OSD called on {int(nc.sum())} "
          f"({100 * nc.mean():.2f}% of shots); mean BP steps per shot {B['iters'].mean():.1f}; "
          f"hard shots that converge between 101 and 1000 steps: {int((B['conv'] & ~R.ok1).sum())} of {int((~R.ok1).sum())}")
    print(f"  wall time per shot (this machine, loaded): converged {1000 * B['wall'][B['conv']].mean():.1f} ms, "
          f"not converged (1000 BP steps + OSD) {1000 * B['wall'][nc].mean():.0f} ms")
    conv_wrong = B["conv"] & B["fail_w"]
    print(f"  converged-but-wrong: {int(conv_wrong.sum())} (of which converged within 100 steps: "
          f"{int((conv_wrong & R.ok1).sum())}); OSD-10 answers wrong: {int((nc & B['fail_w']).sum())} of {int(nc.sum())}; "
          f"OSD-0 answers wrong: {int((nc & B['fail_0']).sum())}")
    print(f"  on the {len(noans)} no-answer shots of BP-SF: BP1000 converged on {int(B['conv'][noans].sum())}, "
          f"BP1000+OSD-10 right on {int((~B['fail_w'][noans]).sum())}, BP1000+OSD-0 right on {int((~B['fail_0'][noans]).sum())}")
    hard_ans = ~R.ok1 & ~is_noans
    print(f"  on the {int(hard_ans.sum())} hard shots BP-SF answered: BP-SF (repository rule) wrong {int(R.fail_serial[hard_ans].sum())}, "
          f"BP1000+OSD-10 wrong {int(B['fail_w'][hard_ans].sum())}")
    add("plain BP, 1000 steps (no OSD; ldpc package)", nc | B["fail_w"], 1.0, float(B["iters"].mean()))
    add("BP1000 + OSD-0", B["fail_0"], 1.0, float(B["iters"].mean()), f"+ OSD-0 solve on {100 * nc.mean():.2f}% of shots")
    add("BP1000 + OSD-10 (osd_cs) = the authors' BP-OSD baseline", B["fail_w"], 1.0, float(B["iters"].mean()),
        f"+ OSD-10 solve on {100 * nc.mean():.2f}% of shots")
    f = R.fail_serial.copy()
    f[noans] = B["fail_w"][noans]
    add("BP-SF, then BP1000+OSD-10 on its no-answer shots", f, W["runs"] + len(noans) / N,
        W["steps"] + B["iters"][noans].sum() / N, f"+ OSD-10 solve on {100 * (nc[noans].sum()) / N:.2f}% of shots")
else:
    print("\n(BP1000+OSD run not complete)")

H = load_bposd(100, "hard")
if H is not None and len(H["ids"]) == len(R.hard_ids):
    assert set(H["ids"].tolist()) == set(R.hard_ids.tolist()) and not H["conv"].any()
    f0, fw = easy_fail.copy(), easy_fail.copy()
    f0[H["ids"]], fw[H["ids"]] = H["fail_0"], H["fail_w"]
    steps = float(R.t1.mean())
    frac = len(R.hard_ids) / N
    print(f"\nBP100+OSD: OSD called on all {len(R.hard_ids)} hard shots ({100 * frac:.2f}% of shots); "
          f"wall per hard shot {1000 * H['wall'].mean():.0f} ms")
    print(f"  on the {len(noans)} no-answer shots: OSD-0 right on {int((~f0[noans]).sum())}, OSD-10 right on {int((~fw[noans]).sum())}")
    add("BP100 + OSD-0", f0, 1.0, steps, f"+ OSD-0 solve on {100 * frac:.2f}% of shots")
    add("BP100 + OSD-10 (osd_cs)", fw, 1.0, steps, f"+ OSD-10 solve on {100 * frac:.2f}% of shots")
    for nm, ff in (("OSD-0", f0), ("OSD-10", fw)):
        f = R.fail_serial.copy()
        f[noans] = ff[noans]
        add(f"BP-SF, then {nm} from the first attempt's beliefs on its no-answer shots", f, W["runs"], W["steps"],
            f"+ {nm} solve on {100 * len(noans) / N:.2f}% of shots")
else:
    print("\n(BP100+OSD as a complete decoder: not run)")
    H = load_bposd(100, "noans")
    if H is not None and set(H["ids"].tolist()) == set(noans.tolist()):
        assert not H["conv"].any()
        print(f"BP100+OSD on the {len(noans)} no-answer shots only (OSD ordered by the first attempt's 100-step beliefs): "
              f"OSD-0 right on {int((~H['fail_0']).sum())}, OSD-10 right on {int((~H['fail_w']).sum())}; "
              f"wall per shot {1000 * H['wall'].mean():.0f} ms")
        for nm, key in (("OSD-0", "fail_0"), ("OSD-10", "fail_w")):
            f = R.fail_serial.copy()
            f[H["ids"]] = H[key]
            add(f"BP-SF, then {nm} from the first attempt's beliefs on its no-answer shots", f, W["runs"], W["steps"],
                f"+ {nm} solve on {100 * len(noans) / N:.2f}% of shots")

# ---------------------------------------------------------------- more effort
M = {}
for fn in sorted(glob.glob(f"{OUT}/more_{code}_?of?.pkl")):
    with open(fn, "rb") as fh:
        M.update(pickle.load(fh))
if len(M) == len(noans):
    assert set(M) == set(noans.tolist())

    def pick(trials, rule):
        conv = [t for t in trials if t["ok"]]
        if not conv:
            return None
        return conv[0] if rule == "serial" else min(conv, key=lambda t: t["cost"])

    def variant(name, get_trials, extra_runs, extra_steps, wait, note=""):
        """get_trials(r) -> retry list in the order the repository rule would scan it."""
        ans = right_s = right_m = right_o = 0
        fs, fm = R.fail_serial.copy(), (R.fail_serial if LEAN else R.fail_mincost).copy()
        er = es = 0.0
        waits = []
        for g, r in M.items():
            tr = get_trials(r)
            a, b = pick(tr, "serial"), pick(tr, "mincost")
            ans += a is not None
            fs[g] = a is None or a["cls"] != true[g]
            fm[g] = b is None or b["cls"] != true[g]
            right_s += not fs[g]
            right_m += not fm[g]
            right_o += any(t["ok"] and t["cls"] == true[g] for t in tr)
            er += extra_runs(r)
            es += extra_steps(r)
            waits.append(wait(r))
        n = len(M)
        print(f"  {name}: answered {ans} of {n}; right: repository rule {right_s}, lowest cost {right_m}, "
              f"perfect picker {right_o} | extra per touched shot: {er / n:.0f} runs, {es / n:.0f} steps; "
              f"per shot over all shots: {er / N:.3f} runs, {es / N:.1f} steps | added wait on a touched shot "
              f"(parallel): mean {np.mean(waits):.0f}, max {np.max(waits):.0f} steps {note}")
        add(f"BP-SF + {name} [repository rule]", fs, W["runs"] + er / N, W["steps"] + es / N, note)
        if not LEAN:
            add(f"BP-SF(lowest cost) + {name} [lowest cost]", fm, W["runs"] + er / N, W["steps"] + es / N, note)

    st = lambda tr: sum(t["steps"] for t in tr)
    fastest = lambda tr, cap: min([t["steps"] for t in tr if t["ok"]], default=cap)
    print(f"\nBP-SF with more of its own effort, on the {len(noans)} no-answer shots only:")
    print(f"  (flip sets of wave 2 / wave 3 that repeat a wave-1 set, mean per shot: "
          f"{np.mean([r['wave2_dup'] for r in M.values()]):.1f} / {np.mean([r['wave3_dup'] for r in M.values()]):.1f} of 100)")
    variant("2nd wave of 100 retries", lambda r: r["wave2"], lambda r: 100, lambda r: st(r["wave2"]),
            lambda r: fastest(r["wave2"], 100))
    variant("3rd wave alone (another seed)", lambda r: r["wave3"], lambda r: 100, lambda r: st(r["wave3"]),
            lambda r: fastest(r["wave3"], 100))
    variant("2nd and 3rd wave (200 retries)", lambda r: r["wave2"] + r["wave3"], lambda r: 200,
            lambda r: st(r["wave2"]) + st(r["wave3"]), lambda r: fastest(r["wave2"] + r["wave3"], 100),
            "(both waves launched together)")

    def capped(r, T):          # the 101 recorded runs continued up to T steps
        out = []
        for t in [r["long_first"]] + r["long"]:
            ok = t["ok"] and t["steps"] <= T
            out.append(dict(ok=ok, steps=min(t["steps"], T), cls=t["cls"] if ok else -1,
                            cost=t["cost"] if ok else np.inf))
        return out
    for T in (200, 400):
        variant(f"same 101 runs continued to {T} steps", lambda r, T=T: capped(r, T), lambda r: 0,
                lambda r, T=T: st(capped(r, T)) - 101 * 100, lambda r, T=T: fastest(capped(r, T), T) - 100,
                "(no new runs: the 101 runs just go on)")
    f1 = [r["first1000"] for r in M.values()]
    print(f"  first attempt alone continued to 1000 steps: converged on {sum(t['ok'] for t in f1)} of {len(M)}, "
          f"right {sum(t['ok'] and t['cls'] == true[g] for g, t in zip(M, f1))}; "
          f"within 200 steps {sum(t['ok'] and t['steps'] <= 200 for t in f1)}, within 400 steps {sum(t['ok'] and t['steps'] <= 400 for t in f1)}")
    # more fresh waves (waves_extra.py): how noisy is "one more wave"?
    X = {}
    for fn in sorted(glob.glob(f"{OUT}/waves_{code}_*.pkl")):
        with open(fn, "rb") as fh:
            for g, r in pickle.load(fh).items():
                X.setdefault(g, {}).update(r)
    if len(X) == len(noans):
        for g in M:
            X[g].update(wave2=M[g]["wave2"], wave3=M[g]["wave3"])
        names = sorted(next(iter(X.values())), key=lambda k: int(k[4:]))
        ans = [sum(any(t["ok"] for t in X[g][k]) for g in X) for k in names]
        rs = [int(sum((pick(X[g][k], "serial") or dict(cls=-1))["cls"] == true[g] for g in X)) for k in names]
        rm = [int(sum((pick(X[g][k], "mincost") or dict(cls=-1))["cls"] == true[g] for g in X)) for k in names]
        print(f"  spread over single fresh waves {[int(k[4:]) for k in names]}: answered {ans} (mean {np.mean(ans):.1f}), "
              f"right by repository rule {rs} (mean {np.mean(rs):.1f}), right by lowest cost {rm} (mean {np.mean(rm):.1f}) of {len(X)}")
        if len(names) > 2:
            for g in M:
                M[g]["all_waves"] = [t for k in names for t in X[g][k]]
            nw = len(names)
            variant(f"waves 2 to {nw + 1} ({100 * nw} retries)", lambda r: r["all_waves"], lambda r: 100 * nw,
                    lambda r: st(r["all_waves"]), lambda r: fastest(r["all_waves"], 100), "(all waves launched together)")
    # everything together
    variant("2nd+3rd wave AND the 101 runs continued to 400 steps",
            lambda r: capped(r, 400) + r["wave2"] + r["wave3"], lambda r: 200,
            lambda r: st(capped(r, 400)) - 10100 + st(r["wave2"]) + st(r["wave3"]),
            lambda r: min(fastest(capped(r, 400), 400) - 100, fastest(r["wave2"] + r["wave3"], 400)))
else:
    print(f"\n(more-effort run not complete: {len(M)} of {len(noans)} shots)")

# ---------------------------------------------------------------- exact minimum cost
files = sorted(glob.glob(f"{OUT}/milp_{code}_*.npz"))
if files:
    E = {}
    for fn in files:
        z = np.load(fn)
        for k, g in enumerate(z["ids"].tolist()):
            E[g] = (bool(z["found"][k]), bool(z["proven"][k]), int(z["cls"][k]), float(z["cost"][k]), float(z["wall"][k]))
    assert set(E) <= set(noans.tolist())
    TOL = 6e-3      # costs read back from a log are rounded to 0.01
    n = len(E)
    found = sum(e[0] for e in E.values())
    proven = sum(e[1] for e in E.values())
    right_p = sum(e[1] and e[2] == true[g] for g, e in E.items())
    right_any = sum(e[0] and e[2] == true[g] for g, e in E.items())
    cheaper = sum(e[1] and e[3] < R.true_cost[g] - TOL for g, e in E.items())
    same = sum(e[1] and abs(e[3] - R.true_cost[g]) <= TOL for g, e in E.items())
    wall = np.array([e[4] for e in E.values()])
    print(f"\nExact minimum-cost answers (integer programming, 60 s limit) on no-answer shots: tried {n} of {len(noans)}: "
          f"answer found {found}, PROVEN optimal {proven}, proven and in the right class {right_p}, "
          f"any returned answer in the right class {right_any}")
    print(f"  of the proven ones: {same} have exactly the true error's cost, {cheaper} are cheaper than the true error "
          f"(wrong class among those: {sum(e[1] and e[3] < R.true_cost[g] - TOL and e[2] != true[g] for g, e in E.items())}); "
          f"solve time: median {np.median(wall):.1f} s, mean {wall.mean():.1f} s, max {wall.max():.1f} s")
    if "B" in dir() and B is not None and len(B["ids"]) == N:
        ids = np.array(sorted(E))
        print(f"  on the same {n} shots: BP1000+OSD-10 right on {int((~B['fail_w'][ids]).sum())}, "
              f"BP1000+OSD-10 answer has the proven minimum cost on "
              f"{sum(E[g][1] and abs(B['cost_w'][g] - E[g][3]) < TOL for g in E)}")
    if n == len(noans):
        f = R.fail_serial.copy()
        for g, e in E.items():
            f[g] = not (e[0] and e[2] == true[g])
        add("BP-SF, then exact minimum-cost answer on its no-answer shots (ceiling)", f, W["runs"], W["steps"],
            f"+ integer program on {100 * n / N:.2f}% of shots; {proven} of {n} proven optimal")
    else:
        est = int(R.fail_serial.sum()) - len(noans) * right_any / max(n, 1)
        print(f"  not all no-answer shots were tried; scaling {right_any}/{n} to all {len(noans)} no-answer shots would give "
              f"about {est:.0f} failures for 'BP-SF, then exact minimum cost on no-answer shots' (an estimate, not a count)")

# ---------------------------------------------------------------- table
print(f"\nSUMMARY TABLE [[{code}]] p={p}, {N} shots (seed {seed}). Every row is paired, on the same shots, against")
print(f"BP-SF repository rule ({int(R.fail_serial.sum())} failures)" + ("" if LEAN else
      f" and against BP-SF lowest-cost rule ({int(R.fail_mincost.sum())} failures)") + ". p = exact two-sided p-value.")
print(f"{'decoder':<78} {'fail':>5} | {'change':>7} {'fixed':>5} {'broken':>6} {'p':>8} | {'fixed':>5} {'broken':>6} {'p':>8} | {'runs/shot':>9} {'steps/shot':>10}  note")
print(f"{'':<78} {'':>5} | {'vs BP-SF repository rule':^29} | {'vs BP-SF lowest cost':^21} |")
for name, fail, runs, steps, note in rows:
    c = lab.compare(fail, R.fail_serial, d, name, quiet=True)
    m = dict(fixed="-", broken="-", p_value=float("nan")) if LEAN else lab.compare(fail, FAIL_MIN, d, name, quiet=True)
    print(f"{name:<78} {c['new']:>5} | {100 * c['change']:>+6.1f}% {c['fixed']:>5} {c['broken']:>6} {c['p_value']:>8.2g} | "
          f"{m['fixed']:>5} {m['broken']:>6} {m['p_value']:>8.2g} | {runs:>9.2f} {steps:>10.1f}  {note}")
