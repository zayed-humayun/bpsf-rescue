"""Whole-decoder schedules that use FINISH, scored over ALL shots of a record set.

    python rescue/finish/schedule_report.py 108      (or 144, 72, 72b)

A schedule is described by
  early   None or (step limit, rounds): FINISH the first attempt right after it
          fails, before any flip retry
  mode    'return': if that gives an answer, return it and skip the retries
          'pool'  : always run the retries too and take the lowest-cost answer
  retry   'serial' (the repository's rule: first converged retry in list order)
          or 'mincost' (lowest-cost converged retry)
  rescue  None or (step limit, rounds, K): when nothing has converged, FINISH
          the K best failed guesses (None = all) and take the lowest-cost answer
The decisions use no truth; the truth is used only to set the failure flags.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import json
import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
import lib  # noqa: E402
from lib import OUT, SETS, answers, by_gid, chain_work, lab, load, pick, ranked, staged_work  # noqa: E402

name = sys.argv[1]
code, p, shots = lib.parse_set(name)
R = lab.records(code, p, shots=shots, seed=lib.SEED)
d = lab.CODES[code]["d"]
main = by_gid(load("main", code, p))
early = by_gid(load("early", code, p))
MAXIT = R.meta["max_iter"]
hard_ids = [int(g) for g in R.hard_ids]
noans = [g for g in hard_ids if not any(t["ok"] for t in R.hard[g]["trials"])]
assert sorted(main) == noans, "main data must cover exactly the no-answer shots"
if early:
    assert sorted(early) == hard_ids
    for g in noans:                         # the two jobs must agree on the first attempt's chain
        e_, m_ = early[g]["chains"][100]["hist"], main[g]["chains"][100][0]["hist"]
        assert e_[:len(m_)] == m_[:len(e_)]
true_cls = R.true_cls                      # scoring only


def schedule(early_cfg=None, mode="pool", retry="mincost", rescue=None, accept=None):
    """Returns per-shot arrays (fail, runs, steps, wait) and the source of each
    hard shot's answer. accept: optional truth-free test on the early chain."""
    fail = (R.ok1 & (R.cls1 != true_cls)).copy()
    runs = np.ones(shots)
    steps = R.t1.astype(float).copy()
    wait = R.t1.astype(float).copy()
    sruns = np.ones(shots)                  # the same on a SERIAL machine that runs retries one
    ssteps = R.t1.astype(float).copy()      # at a time and stops at the first converged one
    src = {}
    for g in hard_ids:
        trials = R.hard[g]["trials"]
        conv = [t for t in trials if t["ok"]]
        cands = []                                  # (cost, class, source)
        e_steps = 0
        if early_cfg is not None:
            L, Rr = early_cfg
            c = early[g]["chains"][L]
            st = [h[0] for h in c["hist"][:Rr]]
            runs[g] += len(st)
            e_steps = sum(st)
            steps[g] += e_steps
            sruns[g] += len(st)
            ssteps[g] += e_steps
            if c["ok"] and len(c["hist"]) <= Rr and (accept is None or accept(c, early[g])):
                cands.append((float(c["cost"]), int(c["cls"]), "early"))
        if mode == "return" and cands:
            ans = cands[0]
            wait[g] += e_steps
        elif mode == "concurrent" and cands:
            # the retries were started together with the residual run; when the residual
            # run converges (after e_steps) everything is stopped and the lowest-cost
            # answer available at that moment is returned
            runs[g] += len(trials)
            steps[g] += sum(min(t["steps"], e_steps) for t in trials)
            sruns[g] += 0
            cands += [(t["cost"], t["cls"], "retry") for t in conv if t["steps"] <= e_steps]
            ans = min(cands, key=lambda a: a[0])
            wait[g] += e_steps
        else:
            runs[g] += len(trials)
            steps[g] += sum(t["steps"] for t in trials)
            first = next((k for k, t in enumerate(trials) if t["ok"]), len(trials) - 1)
            sruns[g] += first + 1
            ssteps[g] += sum(t["steps"] for t in trials[:first + 1])
            if conv:
                if retry == "serial" and not cands:
                    ans = (conv[0]["cost"], conv[0]["cls"], "retry")
                else:
                    cands += [(t["cost"], t["cls"], "retry") for t in conv]
                    ans = min(cands, key=lambda a: a[0])
            elif cands:
                ans = cands[0]
            else:
                ans = None
            # waiting time: stages run one after the other; inside a stage in parallel
            if mode == "return":
                wait[g] += e_steps + (min(t["steps"] for t in conv) if conv else MAXIT)
            else:
                wait[g] += max(e_steps if cands else 0, min(t["steps"] for t in conv) if conv else MAXIT)
            if ans is None and rescue is not None:
                Lr, Rr2, K = rescue[:3]
                rule = rescue[3] if len(rescue) > 3 else "cost"
                shot = main[g]
                a = pick(answers(shot, Lr, Rr2, K), rule)
                done_already = early_cfg is not None and early_cfg[0] == Lr and early_cfg[1] >= Rr2
                only = [j for j in ranked(shot, K) if not (done_already and j == 0)]
                w = (staged_work if rule == "stage" else chain_work)(shot, Lr, Rr2, only=only)
                runs[g] += w[0]
                steps[g] += w[1]
                sruns[g] += w[0]
                ssteps[g] += w[1]
                wait[g] += w[2]
                if a is not None:
                    ans = (a["cost"], a["cls"], "rescue")
        src[g] = None if ans is None else ans[2]
        fail[g] = ans is None or ans[1] != true_cls[g]
    return dict(fail=fail, runs=runs, steps=steps, wait=wait, src=src, sruns=sruns, ssteps=ssteps)


base = schedule(None, "pool", "serial", None)
assert np.array_equal(base["fail"], R.fail_serial)
basem = schedule(None, "pool", "mincost", None)
assert np.array_equal(basem["fail"], R.fail_mincost)
w0 = R.work()
assert abs(base["runs"].mean() - w0["runs"]) < 1e-9 and abs(base["steps"].mean() - w0["steps"]) < 1e-6
assert abs(base["wait"].mean() - w0["wait_mean"]) < 1e-6
summary = {}


def show(label, res, key=None):
    by = {}
    for g, s in res["src"].items():
        k = s or "none"
        by.setdefault(k, [0, 0])
        by[k][0] += 1
        by[k][1] += int(res["fail"][g])
    c1 = lab.compare(res["fail"], R.fail_serial, d, label[:52].ljust(52), "BP-SF", quiet=True)
    c2 = lab.compare(res["fail"], R.fail_mincost, d, label, "mincost", quiet=True)
    hard = np.array(hard_ids)
    print(f"{label[:58]:<58} fails {c1['new']:>5} | vs BP-SF {c1['base']} ({100 * c1['change']:+.1f}%) fixed {c1['fixed']:>3} "
          f"broken {c1['broken']:>3} p={c1['p_value']:.2g} | vs lowest-cost {c2['base']} fixed {c2['fixed']:>3} "
          f"broken {c2['broken']:>3} p={c2['p_value']:.2g}")
    print(f"{'':<8}work/shot: {res['runs'].mean():6.2f} runs ({res['runs'].mean() - base['runs'].mean():+.2f}), "
          f"{res['steps'].mean():7.1f} steps ({res['steps'].mean() - base['steps'].mean():+.1f}); "
          f"wait mean {res['wait'].mean():6.2f} ({res['wait'].mean() - base['wait'].mean():+.2f}), "
          f"p99 {np.percentile(res['wait'], 99):.0f}, p99.9 {np.percentile(res['wait'], 99.9):.0f}, max {res['wait'].max():.0f}; "
          f"hard shots: {res['runs'][hard].mean():.1f} runs, {res['steps'][hard].mean():.0f} steps")
    print(f"{'':<8}serial machine (retries one by one, stop at the first converged; only meaningful with the repository rule): "
          f"{res['sruns'].mean():.3f} runs ({res['sruns'].mean() - base['sruns'].mean():+.3f}), "
          f"{res['ssteps'].mean():.1f} steps ({res['ssteps'].mean() - base['ssteps'].mean():+.1f})")
    print(f"{'':<8}answers by source (count, of which wrong class): "
          + ", ".join(f"{k} {v[0]} ({v[1]})" for k, v in sorted(by.items())))
    if key:
        summary[key] = dict(label=label, new_fail=c1["new"], base_serial=c1["base"], fixed=c1["fixed"],
                            broken=c1["broken"], p=c1["p_value"], base_mincost=c2["base"],
                            fixed_mc=c2["fixed"], broken_mc=c2["broken"], p_mc=c2["p_value"],
                            runs=float(res["runs"].mean()), steps=float(res["steps"].mean()),
                            extra_runs=float(res["runs"].mean() - base["runs"].mean()),
                            extra_steps=float(res["steps"].mean() - base["steps"].mean()),
                            wait_mean=float(res["wait"].mean()),
                            extra_wait=float(res["wait"].mean() - base["wait"].mean()),
                            wait_p99=float(np.percentile(res["wait"], 99)),
                            wait_p999=float(np.percentile(res["wait"], 99.9)), wait_max=float(res["wait"].max()),
                            serial_runs=float(res["sruns"].mean()), serial_steps=float(res["ssteps"].mean()),
                            serial_extra_runs=float(res["sruns"].mean() - base["sruns"].mean()),
                            serial_extra_steps=float(res["ssteps"].mean() - base["ssteps"].mean()),
                            by_source={k: v for k, v in by.items()})
    return res


print(f"=== {code} p={p}, {shots:,} shots; hard shots {len(hard_ids)} ({100 * len(hard_ids) / shots:.1f}%), "
      f"no-answer shots {len(noans)}; BP-SF work per shot {w0['runs']:.2f} runs, {w0['steps']:.0f} steps, "
      f"wait mean {w0['wait_mean']:.2f}")
print("\n--- reference ---")
show("repository BP-SF (first converged retry)", base, "bpsf")
show("BP-SF, lowest-cost retry", basem, "bpsf_mincost")
RES = [(100, 3, None, "cost"), (100, 3, None, "stage"), (100, 3, 20, "cost"), (20, 10, None, "cost"),
       (20, 10, None, "stage"), (20, 5, None, "cost"), (100, 1, None, "cost")]
_rmax = {L: max(len(c["hist"]) for s in main.values() for c in s["chains"][L] if c is not None)
         for L in next(iter(main.values()))["chains"]} if main else {}
RES = [r for r in RES if r[0] in _rmax and r[1] <= _rmax[r[0]]]
print("\n--- SAFEST: BP-SF unchanged, FINISH only when nothing converged ---")
print("    (rule 'cost': run all rounds, lowest-cost answer; rule 'stage': stop after the first round that gives an answer)")
for Lr, Rr, K, rule in RES:
    tag = f"rescue {K or 'all'} guesses, L{Lr}, {Rr} rounds, {rule}"
    show(f"repository BP-SF + {tag}", schedule(None, "pool", "serial", (Lr, Rr, K, rule)), f"safe_serial_{Lr}_{Rr}_{K or 'all'}_{rule}")
    show(f"lowest-cost BP-SF + {tag}", schedule(None, "pool", "mincost", (Lr, Rr, K, rule)), f"safe_mincost_{Lr}_{Rr}_{K or 'all'}_{rule}")

if early:
    # which (limit, rounds) the early job stored for this record set
    _plan = {L: (3 if L != 20 else 5) for L in next(iter(early.values()))["chains"]}
    if code == "72":
        _plan = {100: 1}
    ECFG = {(L, r) for L, rm in _plan.items() for r in range(1, rm + 1)}
    print("\n--- 4a. What does finishing the FIRST ATTEMPT give on every hard shot? ---")
    for L, Rr in ((100, 1), (100, 2), (100, 3), (50, 1), (50, 3), (20, 1), (20, 3), (20, 5)):
        if (L, Rr) not in ECFG:
            continue
        n_e = wrong_e = both = wrong_e_both = wrong_s = wrong_m = agree_s = agree_m = noans_e = noans_e_right = 0
        st_all = []
        for g in hard_ids:
            c = early[g]["chains"][L]
            st_all.append(sum(h[0] for h in c["hist"][:Rr]))
            if not (c["ok"] and len(c["hist"]) <= Rr):
                continue
            n_e += 1
            wrong_e += c["cls"] != true_cls[g]
            a_s, a_m = R.answer(g, "serial"), R.answer(g, "mincost")
            if a_s is None:
                noans_e += 1
                noans_e_right += c["cls"] == true_cls[g]
                continue
            both += 1
            wrong_e_both += c["cls"] != true_cls[g]
            wrong_s += a_s[1] != true_cls[g]
            wrong_m += a_m[1] != true_cls[g]
            agree_s += a_s[1] == c["cls"]
            agree_m += a_m[1] == c["cls"]
        print(f"limit {L:>3}, {Rr} round(s): answers {n_e:>5} of {len(hard_ids)} hard shots ({100 * n_e / len(hard_ids):.0f}%), "
              f"wrong class {wrong_e} ({100 * wrong_e / max(n_e, 1):.2f}%) | on the {both} shots BP-SF also answers: early wrong {wrong_e_both}, "
              f"BP-SF wrong {wrong_s} (repo rule) / {wrong_m} (lowest cost), same class as repo rule {agree_s}, as lowest cost {agree_m} "
              f"| no-answer shots answered early: {noans_e} ({noans_e_right} right) | chain steps mean {np.mean(st_all):.0f}")
    pf = by_gid(load("pf", code, p))
    if pf:
        assert sorted(pf) == hard_ids
        print("CONTROL (PATIENCE on the first attempt): let the first attempt simply run longer")
        for T, (L, Rr) in ((200, (100, 1)), (300, (100, 2)), (400, (100, 3))):
            if T > next(iter(pf.values()))["limit"] or (L, Rr) not in ECFG:
                continue
            sel = {g for g in hard_ids if pf[g]["ok"] and pf[g]["steps"] <= T}
            fin = {g for g in hard_ids if early[g]["chains"][L]["ok"] and len(early[g]["chains"][L]["hist"]) <= Rr}
            extra = np.mean([min(pf[g]["steps"], T) - 100 for g in hard_ids])
            fsteps = np.mean([sum(h[0] for h in early[g]["chains"][L]["hist"][:Rr]) for g in hard_ids])
            print(f"   first attempt with {T} steps: converges on {len(sel):>5} of {len(hard_ids)} hard shots ({100 * len(sel) / len(hard_ids):.0f}%), "
                  f"wrong class {sum(pf[g]['cls'] != true_cls[g] for g in sel)}, {extra:.0f} extra steps per hard shot | "
                  f"FINISH (limit {L}, {Rr} round(s)): {len(fin)} ({100 * len(fin) / len(hard_ids):.0f}%), {fsteps:.0f} extra steps | "
                  f"both {len(sel & fin)}, only FINISH {len(fin - sel)}, only PATIENCE {len(sel - fin)}")
    print("accuracy of early answers by how they were obtained (limit 100, up to 3 rounds):")
    for lo, hi, lab_ in ((1, 1, "round 1"), (2, 2, "round 2"), (3, 3, "round 3")):
        if (100, hi) not in ECFG:
            continue
        sel = [g for g in hard_ids if early[g]["chains"][100]["ok"] and lo <= len(early[g]["chains"][100]["hist"]) <= hi]
        print(f"   converged in {lab_}: {len(sel)} answers, {sum(early[g]['chains'][100]['cls'] != true_cls[g] for g in sel)} wrong")
    for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 50), (51, 100)):
        sel = [g for g in hard_ids if early[g]["chains"][100]["ok"] and len(early[g]["chains"][100]["hist"]) == 1
               and lo <= early[g]["chains"][100]["hist"][0][0] <= hi]
        print(f"   round 1 in {lo}-{hi} steps: {len(sel)} answers, {sum(early[g]['chains'][100]['cls'] != true_cls[g] for g in sel)} wrong")
    for lo, hi in ((1, 2), (3, 4), (5, 8), (9, 16), (17, 999)):
        sel = [g for g in hard_ids if early[g]["chains"][100]["ok"] and lo <= early[g]["unsat"] <= hi]
        tot = sum(lo <= early[g]["unsat"] <= hi for g in hard_ids)
        print(f"   first attempt left {lo}-{hi} checks unsatisfied: {tot} hard shots, {len(sel)} answered, "
              f"{sum(early[g]['chains'][100]['cls'] != true_cls[g] for g in sel)} wrong")

    rescue_std = RES[0] if RES else None
    print("\n--- 4b. Schedules with early finishing (rescue = all guesses, limit 100, 3 rounds) ---")
    for L, Rr in ((100, 1), (100, 3), (50, 3), (20, 5)):
        if (L, Rr) not in ECFG:
            continue
        show(f"EARLY-RETURN: finish 1st attempt (L{L}, R{Rr}); else BP-SF lowest cost; else rescue",
             schedule((L, Rr), "return", "mincost", rescue_std), f"early_return_{L}_{Rr}")
    for L, Rr in ((100, 1), (100, 3), (20, 5)):
        if (L, Rr) not in ECFG:
            continue
        show(f"EARLY-RETURN (L{L}, R{Rr}), retries picked by repository rule; rescue",
             schedule((L, Rr), "return", "serial", rescue_std), f"early_return_serial_{L}_{Rr}")
    for L, Rr in ((100, 1), (100, 3), (20, 5)):
        if (L, Rr) not in ECFG:
            continue
        show(f"POOL: retries + finished 1st attempt (L{L}, R{Rr}), lowest cost of all; rescue",
             schedule((L, Rr), "pool", "mincost", rescue_std), f"pool_{L}_{Rr}")
    for L in (100, 50, 20):
        if (L, 1) not in ECFG:
            continue
        show(f"CONCURRENT: retries and the residual run (L{L}, R1) start together; stop when it converges; rescue",
             schedule((L, 1), "concurrent", "mincost", rescue_std), f"concurrent_{L}_1")
    if (100, 2) in ECFG:
        show("EARLY-RETURN (L100, R2); else BP-SF lowest cost; else rescue",
             schedule((100, 2), "return", "mincost", rescue_std), "early_return_100_2")
    show("EARLY-RETURN (L100, R1) without any rescue", schedule((100, 1), "return", "mincost", None), "early_return_100_1_norescue")
    if (100, 3) in ECFG:
        show("EARLY-RETURN (L100, R3) without any rescue", schedule((100, 3), "return", "mincost", None), "early_return_100_3_norescue")
    # truth-free acceptance tests for the early answer
    show("EARLY-RETURN (L100, R1) only if the residual run took <= 20 steps; rescue",
         schedule((100, 1), "return", "mincost", rescue_std, accept=lambda c, e: c["hist"][0][0] <= 20), "early_return_100_1_fast20")
    if (100, 3) in ECFG:
        show("EARLY-RETURN (L100, R3) only if 1st attempt left <= 8 unsatisfied checks; rescue",
             schedule((100, 3), "return", "mincost", rescue_std, accept=lambda c, e: e["unsat"] <= 8), "early_return_100_3_unsat8")

with open(f"{OUT}/summary_{name.replace(':', '_')}{lib.TAG}.json", "w") as f:
    json.dump(dict(code=code, p=p, shots=shots, hard=len(hard_ids), noans=len(noans), work=w0, rows=summary), f, indent=1)
