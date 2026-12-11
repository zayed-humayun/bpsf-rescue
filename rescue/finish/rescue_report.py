"""FINISH on the no-answer shots: reproduction of the scout, ablations, controls,
and the analysis of wrong answers.

    python rescue/finish/rescue_report.py 108      (or 144, 72, 72b)

Reads the files written by run.py. The truth is used only to score.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish")
import lib  # noqa: E402
from lib import load_parts, SETS, answers, chain_work, fmt, lab, load, pick, score_rescue, staged_work  # noqa: E402

name = sys.argv[1]
code, p, shots = lib.parse_set(name)
suffix = sys.argv[2] if len(sys.argv) > 2 else ""
R = lab.records(code, p, shots=shots, seed=lib.SEED)
d = lab.CODES[code]["d"]
main = load("main", code, p) if not suffix else None
if suffix:
    import pickle
    main = pickle.load(open(ROOT + f"/rescue/finish/out/main_{code}_p{p}{lib.TAG}.pkl{suffix}", "rb"))
ctrl = load_parts("ctrl", code, p)
n = len(main)
true = {s["gid"]: int(R.true_cls[s["gid"]]) for s in main}          # scoring only
nguess = len(main[0]["unsat"])
limits = sorted(main[0]["chains"], reverse=True)
rmax = {L: max(max(len(c["hist"]) for c in s["chains"][L]) for s in main) for L in limits}
print(f"=== {code} p={p}, {shots:,} shots: BP-SF fails {int(R.fail_serial.sum())} (repository rule), "
      f"{int(R.fail_mincost.sum())} (lowest cost), {int(R.fail_oracle.sum())} (perfect picker). "
      f"No-answer shots: {n}; failed guesses per shot: {nguess}")
print("unsatisfied checks: best failed guess median", np.median([s["unsat"].min() for s in main]),
      "| typical failed guess median", np.median([np.median(s["unsat"]) for s in main]),
      "| first attempt median", np.median([s["unsat"][0] for s in main]))
print("chains stored: " + ", ".join(f"limit {L}: up to {rmax[L]} rounds" for L in limits))

print("\n--- 1. Reproduction of the scout (step limit 100, pick lowest cost) ---")
for Rr in (1, 3):
    for K in (1, 5, 20, None):
        r = score_rescue(R, main, 100, Rr, K)
        print(f"finish best {str(K or 'all'):>3} failed guesses, {Rr} round(s): {fmt(r)}")
for s in main:                      # the scout kept every guess tied with the 20th best
    thr = np.sort(s["unsat"])[19] if len(s["unsat"]) > 19 else s["unsat"].max()
    s["tie20"] = [j for j in range(len(s["unsat"])) if s["unsat"][j] <= thr]
for Rr in (1, 3):
    ans_n = right = 0
    for s in main:
        a = pick(answers(s, 100, Rr, only=s["tie20"]))
        ans_n += a is not None
        right += a is not None and a["cls"] == true[s["gid"]]
    print(f"finish best 20 incl. ties (the scout's rule), {Rr} round(s): {ans_n} answered {right} right")
r = score_rescue(R, main, 100, 1, only=[0])
print(f"finish the first attempt only, 1 round : {fmt(r)}")
r = score_rescue(R, main, 100, 3, only=[0])
print(f"finish the first attempt only, 3 rounds: {fmt(r)}")

print("\n--- 2a. Rounds x step limit (all failed guesses, pick lowest cost) ---")
for L in limits:
    for Rr in (1, 2, 3, 5, 10):
        if Rr > rmax[L] and Rr > 3:
            continue
        print(f"limit {L:>3}, {Rr:>2} rounds: {fmt(score_rescue(R, main, L, Rr))}")

print("\n--- 2b. How many failed guesses to finish (ranked by unsatisfied checks) ---")
R20 = rmax[20]                 # the most rounds stored for limit 20 (10 on the large codes)
for L, Rr in [(100, 3), (20, R20)] + ([(100, 10)] if rmax[100] >= 10 else []):
    for K in (1, 5, 20, None):
        print(f"limit {L:>3}, {Rr:>2} rounds, best {str(K or 'all'):>3}: {fmt(score_rescue(R, main, L, Rr, K))}")
    for K in (5, 20):           # control: the FIRST K in BP-SF's order instead of the best K
        print(f"limit {L:>3}, {Rr:>2} rounds, first {K:>2} in list order: "
              f"{fmt(score_rescue(R, main, L, Rr, only=list(range(K))))}")

print("\n--- 2c. Step limit of a residual run, ONE round (read off the limit-100 run:")
print("        a run that converges within t steps is the same for every limit >= t) ---")
for lim in (10, 20, 30, 50, 100):
    ans_n = right = 0
    steps = 0
    for s in main:
        a = [dict(j=j, cls=c["cls"], cost=c["cost"]) for j, c in enumerate(s["chains"][100])
             if c["ok"] and len(c["hist"]) == 1 and c["hist"][0][0] <= lim]
        steps += sum(min(c["hist"][0][0], lim) for c in s["chains"][100])
        if a:
            b = min(a, key=lambda x: x["cost"])
            ans_n += 1
            right += b["cls"] == true[s["gid"]]
    print(f"limit {lim:>3}, 1 round: {ans_n:>4} answered {right:>4} right {ans_n - right:>3} wrong | "
          f"{steps / n:>7.0f} steps per no-answer shot")
st = [c["hist"][0][0] for s in main for c in s["chains"][100] if c["ok"] and len(c["hist"]) == 1]
if st:
    print(f"steps of a residual run that converges in round 1: median {np.median(st):.0f}, "
          f"90% within {np.percentile(st, 90):.0f}, max {max(st)}")
fin = [np.mean([c["ok"] and len(c["hist"]) == 1 for c in s["chains"][100]]) for s in main]
fin3 = [np.mean([c["ok"] and len(c["hist"]) <= 3 for c in s["chains"][100]]) for s in main]
print(f"share of a shot's failed guesses that finish: 1 round mean {np.mean(fin):.3f}, 3 rounds mean {np.mean(fin3):.3f}")
stuck = np.mean([c["stop"] == "stuck" for s in main for c in s["chains"][100]])
print(f"chains that stop early because the leftover syndrome repeats (limit 100): {stuck:.2f}")

print("\n--- 2d. How to pick among finished answers ---")
rules = [("cost", "lowest cost"), ("stage", "first round with an answer, then cost"),
         ("rounds", "fewest rounds"), ("steps", "first to finish (fewest steps)"),
         ("unsat", "guess with fewest unsatisfied checks"), ("vote", "most common class"),
         ("like", "class with largest summed probability")]
cfgs = [(100, 3), (20, R20)] + ([(100, 10)] if rmax[100] >= 10 else [])
for L, Rr in cfgs:
    for rule, label in rules:
        r = score_rescue(R, main, L, Rr, None, rule)
        print(f"limit {L:>3}, {Rr:>2} rounds, {label:<38}: {r['answered']:>4} answered {r['right']:>4} right {r['wrong']:>3} wrong")
    orc = sum(any(a["cls"] == true[s["gid"]] for a in answers(s, L, Rr)) for s in main)
    print(f"limit {L:>3}, {Rr:>2} rounds, {'PERFECT PICKER (bound, uses truth)':<38}: {'':>4}          {orc:>4} right")


def pooled(s, cfgs):
    a = []
    for L, Rr in cfgs:
        a += [dict(x, L=L) for x in answers(s, L, Rr)]
    return a


if len(limits) > 1:
    for rule, label in rules[:1] + rules[5:]:
        ans_n = right = 0
        for s in main:
            a = pick(pooled(s, cfgs[:2]), rule)
            if a:
                ans_n += 1
                right += a["cls"] == true[s["gid"]]
        print(f"both configurations pooled, {label:<27}: {ans_n:>4} answered {right:>4} right {ans_n - right:>3} wrong")
    orc = sum(any(a["cls"] == true[s["gid"]] for a in pooled(s, cfgs[:2])) for s in main)
    print(f"both configurations pooled, PERFECT PICKER (bound)     :               {orc:>4} right")

# ------------------------------------------------------------------ controls
if ctrl is not None:
    print("\n--- 3. Controls on the same no-answer shots (pick lowest cost) ---")
    all_main, n_all = main, n
    cg = {c["gid"] for c in ctrl}
    main = [s for s in main if s["gid"] in cg]          # the shots the controls were run on
    n = len(main)
    assert [c["gid"] for c in ctrl] == [s["gid"] for s in main]
    print(f"controls were run on {n} of the {n_all} no-answer shots" +
          ("" if n == n_all else " (a slice of the shot list, chosen by shot number); FINISH rows below use the same shots"))
    rows = []
    for T in (200, 300, 400):
        ans_n = right = 0
        steps = 0
        for c in ctrl:
            conv = [(cost, cls) for ok, st, cls, cost in c["patience"] if ok and st <= T]
            steps += sum(min(st, T) - 100 for ok, st, cls, cost in c["patience"])
            if conv:
                ans_n += 1
                right += min(conv)[1] == true[c["gid"]]
        rows.append((f"PATIENCE: the same {nguess} runs with {T} steps", ans_n, right, nguess, steps / n))
    for ws in ((2,), (2, 3)):
        ans_n = right = 0
        steps = runs = 0
        for c in ctrl:
            conv = [(cost, cls) for w in ws for ok, st, cls, cost in c["waves"][w] if ok]
            steps += sum(st for w in ws for ok, st, cls, cost in c["waves"][w])
            runs += sum(len(c["waves"][w]) for w in ws)
            if conv:
                ans_n += 1
                right += min(conv)[1] == true[c["gid"]]
        rows.append((f"MORE RETRIES: wave{'s' if len(ws) > 1 else ''} {'+'.join(map(str, ws))} of flip retries",
                     ans_n, right, runs / n, steps / n))
    for L, Rr in [(100, 1), (100, 2), (100, 3), (20, 3), (20, 5), (20, 10)]:
        if L not in limits or Rr > rmax[L]:
            continue
        r = score_rescue(R, main, L, Rr)
        rows.append((f"FINISH all, limit {L}, {Rr} round(s)", r["answered"], r["right"], r["runs"], r["steps"]))
        r = score_rescue(R, main, L, Rr, 20)
        rows.append((f"FINISH best 20, limit {L}, {Rr} round(s)", r["answered"], r["right"], r["runs"], r["steps"]))
    rows.sort(key=lambda r: r[4])
    print(f"{'method':<46}{'answered':>9}{'right':>7}{'wrong':>7}{'extra runs':>12}{'extra steps':>13}   (per no-answer shot)")
    for nm, a, r, runs, steps in rows:
        print(f"{nm:<46}{a:>9}{r:>7}{a - r:>7}{runs:>12.1f}{steps:>13.0f}")
    # paired: FINISH 3 rounds vs PATIENCE 400 and vs waves 2+3
    fin_ok = {s["gid"]: (lambda a: a is not None and a["cls"] == true[s["gid"]])(pick(answers(s, 100, 3))) for s in main}
    pat_ok, wav_ok = {}, {}
    for c in ctrl:
        conv = [(cost, cls) for ok, st, cls, cost in c["patience"] if ok and st <= 400]
        pat_ok[c["gid"]] = bool(conv) and min(conv)[1] == true[c["gid"]]
        conv = [(cost, cls) for w in (2, 3) for ok, st, cls, cost in c["waves"][w] if ok]
        wav_ok[c["gid"]] = bool(conv) and min(conv)[1] == true[c["gid"]]
    for nm, other in (("PATIENCE 400", pat_ok), ("waves 2+3", wav_ok)):
        both = sum(fin_ok[g] and other[g] for g in fin_ok)
        onlyf = sum(fin_ok[g] and not other[g] for g in fin_ok)
        onlyo = sum(other[g] and not fin_ok[g] for g in fin_ok)
        print(f"paired, FINISH all/limit 100/3 rounds vs {nm}: both right {both}, only FINISH {onlyf}, "
              f"only {nm} {onlyo}, p = {lab.mcnemar(onlyf, onlyo):.3g}")
    # paired comparisons at (about) equal extra BP steps
    def fin_right(L, Rr, K=None):
        return {s["gid"]: (lambda a: a is not None and a["cls"] == true[s["gid"]])(pick(answers(s, L, Rr, K))) for s in main}

    def pat_right(T):
        out = {}
        for c in ctrl:
            conv = [(cost, cls) for ok, st, cls, cost in c["patience"] if ok and st <= T]
            out[c["gid"]] = bool(conv) and min(conv)[1] == true[c["gid"]]
        return out

    def wave_right(ws):
        out = {}
        for c in ctrl:
            conv = [(cost, cls) for w in ws for ok, st, cls, cost in c["waves"][w] if ok]
            out[c["gid"]] = bool(conv) and min(conv)[1] == true[c["gid"]]
        return out

    print("paired at about equal extra steps (right answers; 'only A' = A right and B not):")
    for (la, a), (lb, b) in (
            (("FINISH all L100 R1", fin_right(100, 1)), ("wave 2", wave_right((2,)))),
            (("FINISH all L100 R1", fin_right(100, 1)), ("PATIENCE 200", pat_right(200))),
            (("FINISH all L20 R5", fin_right(20, 5)), ("wave 2", wave_right((2,)))),
            (("FINISH all L20 R5", fin_right(20, 5)), ("PATIENCE 200", pat_right(200))),
            (("FINISH all L100 R2", fin_right(100, 2)), ("waves 2+3", wave_right((2, 3)))),
            (("FINISH all L100 R2", fin_right(100, 2)), ("PATIENCE 300", pat_right(300))),
            # FINISH with short residual runs uses LESS than half the steps of two more waves
            (("FINISH all L20 R5", fin_right(20, 5)), ("waves 2+3", wave_right((2, 3)))),
            (("FINISH all L20 R5", fin_right(20, 5)), ("PATIENCE 300", pat_right(300))),
            (("FINISH all L100 R3", fin_right(100, 3)), ("PATIENCE 400", pat_right(400)))):
        oa = sum(a[g] and not b[g] for g in a)
        ob = sum(b[g] and not a[g] for g in a)
        print(f"   {la:<19} {sum(a.values()):>3} right vs {lb:<13} {sum(b.values()):>3} right: only {la} {oa}, only {lb} {ob}, "
              f"p = {lab.mcnemar(oa, ob):.3g}")
    # everything together: FINISH + patience + waves, lowest cost
    ans_n = right = 0
    for s, c in zip(main, ctrl):
        allc = [(a["cost"], a["cls"]) for a in answers(s, 100, 3)]
        allc += [(cost, cls) for ok, st, cls, cost in c["patience"] if ok]
        allc += [(cost, cls) for w in (2, 3) for ok, st, cls, cost in c["waves"][w] if ok]
        if allc:
            ans_n += 1
            right += min(allc)[1] == true[s["gid"]]
    print(f"FINISH (limit 100, 3 rounds) + PATIENCE 400 + waves 2+3 pooled, lowest cost: {ans_n} answered, {right} right")
    main, n = all_main, n_all

# ------------------------------------------------------------------ the scout's controls, all shots
import os  # noqa: E402
scout = ROOT + f"/rescue/scouts/rescue_scout_{code}_p{p}.npy"
if lib.SEED == 1 and os.path.exists(scout):
    arr = np.load(scout)                # per shot: gid, then right/wrong for each method of the scout
    if sorted(int(g) for g in arr[:, 0]) == [s["gid"] for s in main]:
        print("\n--- 3b. Controls measured by the scout on ALL no-answer shots (its saved per-shot results) ---")
        osd = {int(r[0]): bool(r[1]) for r in arr}          # plain OSD-0 on the first attempt's beliefs
        wave2 = {int(r[0]): bool(r[-1]) for r in arr}       # second wave of 100 flip retries
        for (la, a), (lb, b) in ((("FINISH all L100 R1", None), ("second wave of retries (scout)", wave2)),
                                 (("FINISH all L20 R5", None), ("second wave of retries (scout)", wave2)),
                                 (("FINISH all L100 R3", None), ("plain OSD-0 (scout)", osd)),
                                 (("FINISH all L100 R1", None), ("plain OSD-0 (scout)", osd))):
            L, Rr = (100, int(la[-1])) if "L100" in la else (20, 5)
            if Rr > rmax[L]:
                continue
            a = {s["gid"]: (lambda x: x is not None and x["cls"] == true[s["gid"]])(pick(answers(s, L, Rr))) for s in main}
            oa = sum(a[g] and not b[g] for g in a)
            ob = sum(b[g] and not a[g] for g in a)
            print(f"   {la:<19} {sum(a.values()):>3} right vs {lb:<31} {sum(b.values()):>3} right of {len(a)}: "
                  f"only FINISH {oa}, only the control {ob}, p = {lab.mcnemar(oa, ob):.3g}")

# ------------------------------------------------------------------ wrong answers
print("\n--- 5. The wrong answers (limit 100, 3 rounds, all failed guesses, lowest cost) ---")


def auc(pos, neg):
    """Chance that a right answer has a larger value than a wrong one (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


for L, Rr in cfgs:
    feats = []
    for s in main:
        a = answers(s, L, Rr)
        if not a:
            continue
        b = pick(a, "cost")
        classes = {}
        for x in a:
            classes.setdefault(x["cls"], []).append(x["cost"])
        other = [min(v) for c, v in classes.items() if c != b["cls"]]
        feats.append(dict(
            below_truth=b["cost"] < float(R.true_cost[s["gid"]]) - 1e-9,   # truth: analysis only
            right=b["cls"] == true[s["gid"]],                       # truth: scoring only
            has_right=true[s["gid"]] in classes,                    # truth: scoring only
            margin=(min(other) - b["cost"]) if other else 99.0,
            nclasses=len(classes), nans=len(a), share=len(classes[b["cls"]]) / len(a),
            votes=len(classes[b["cls"]]), cost=b["cost"], rounds=b["rounds"], steps=b["steps"],
            unsat=b["unsat"], minunsat=int(s["unsat"].min())))
    rt = [f for f in feats if f["right"]]
    wr = [f for f in feats if not f["right"]]
    ndist = [len({x["key"] for x in answers(s, L, Rr)}) for s in main if answers(s, L, Rr)]
    print(f"limit {L}, {Rr} rounds: distinct finished answers per answered shot: median {np.median(ndist):.0f}, "
          f"mean {np.mean(ndist):.1f}")
    print(f"limit {L}, {Rr} rounds: {len(feats)} answered, {len(rt)} right, {len(wr)} wrong; "
          f"right class present among the finished answers in {sum(f['has_right'] for f in feats)} "
          f"(of the {len(wr)} wrong picks, {sum(f['has_right'] for f in wr)} had the right class available)")
    print(f"   of the {len(wr)} wrong picks, {sum(f['below_truth'] for f in wr)} cost LESS than the true error "
          f"(no lowest-cost decoder could get those right); of the {len(rt)} right picks, "
          f"{sum(f['below_truth'] for f in rt)} cost less than the true error")
    print(f"   {'feature of the picked answer':<44}{'median right':>13}{'median wrong':>13}{'AUC':>7}")
    for key, label, sign in (("margin", "cost margin to the best other class", 1),
                             ("share", "share of finished answers in its class", 1),
                             ("votes", "number of finished answers in its class", 1),
                             ("nans", "number of finished answers", 1),
                             ("nclasses", "number of distinct classes (fewer = better)", -1),
                             ("cost", "cost of the answer (lower = better)", -1),
                             ("rounds", "rounds needed (fewer = better)", -1),
                             ("steps", "BP steps of its chain (fewer = better)", -1),
                             ("unsat", "unsatisfied checks of its guess (fewer)", -1),
                             ("minunsat", "fewest unsatisfied checks in the shot", -1)):
        a_ = auc([sign * f[key] for f in rt], [sign * f[key] for f in wr])
        print(f"   {label:<44}{np.median([f[key] for f in rt]) if rt else float('nan'):>13.2f}"
              f"{np.median([f[key] for f in wr]) if wr else float('nan'):>13.2f}{a_:>7.2f}")
    one = [f for f in feats if f["nclasses"] == 1]
    many = [f for f in feats if f["nclasses"] > 1]
    print(f"   all finished answers agree on the class: {len(one)} shots, {sum(f['right'] for f in one)} right, "
          f"{sum(not f['right'] for f in one)} wrong | more than one class: {len(many)} shots, "
          f"{sum(f['right'] for f in many)} right, {sum(not f['right'] for f in many)} wrong")
    for key, thr_list in (("margin", (1, 2, 5, 10)), ("votes", (2, 3, 5)), ("nans", (2, 3, 5, 10))):
        for thr in thr_list:
            sel = [f for f in feats if f[key] >= thr]
            print(f"   keep only answers with {key} >= {thr:<3}: {len(sel):>4} kept, {sum(f['right'] for f in sel):>4} right, "
                  f"{sum(not f['right'] for f in sel):>3} wrong (dropped: {sum(f['right'] for f in feats) - sum(f['right'] for f in sel)} right, "
                  f"{sum(not f['right'] for f in feats) - sum(not f['right'] for f in sel)} wrong)")

# ------------------------------------------------------------------ whole decoder, rescue only
print("\n--- Whole decoder with the rescue added (all shots) ---")
for L, Rr, K, rule in [(100, 1, None, "cost"), (100, 3, None, "cost"), (100, 3, None, "stage"), (100, 3, 20, "cost"),
                       (20, 3, None, "cost"), (20, 5, None, "cost"), (20, 10, None, "cost"), (20, 10, None, "stage"),
                       (20, 10, 20, "cost")]:
    if L not in limits or Rr > rmax[L]:
        continue
    for base_name, base in (("repository rule", R.fail_serial), ("lowest cost", R.fail_mincost)):
        fail = base.copy()
        runs = steps = 0
        for s in main:
            a = pick(answers(s, L, Rr, K), rule)
            fail[s["gid"]] = a is None or a["cls"] != true[s["gid"]]
            w = (staged_work if rule == "stage" else chain_work)(s, L, Rr, K)
            runs, steps = runs + w[0], steps + w[1]
        lab.compare(fail, R.fail_serial, d,
                    f"FINISH {str(K or 'all')}/L{L}/R{Rr}/{rule} + {base_name}"[:48].ljust(48), "BP-SF")
    print(f"      extra work per shot over ALL shots: {runs / shots:.3f} runs, {steps / shots:.1f} steps "
          f"(BP-SF itself: {R.work()['runs']:.2f} runs, {R.work()['steps']:.0f} steps)")
