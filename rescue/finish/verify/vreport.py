"""Verifier's tables for one record set (works on partial output too).

    python vreport.py CODE P SHOTS SEED [MAXGID]

Decisions (which answer is returned) use no truth; R.true_cls is used only to
set failure flags / count right answers.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

import json
import sys

import numpy as np

sys.path.insert(0, ROOT + "/rescue/finish/verify")
from vrun import lab, noans_ids, path_of, read_stream  # noqa: E402

code, p, shots, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
maxgid = int(sys.argv[5]) if len(sys.argv) > 5 else None
R = lab.records(code, p, shots=shots, seed=seed, verbose=False)
d = lab.CODES[code]["d"]
true = R.true_cls                                   # scoring only
noans = noans_ids(R)
main = {r["gid"]: r for r in read_stream(path_of("main", code, p, seed))}
waves = {r["gid"]: r for r in read_stream(path_of("waves", code, p, seed))}
pat = {r["gid"]: r for r in read_stream(path_of("patience", code, p, seed))}
todo = [g for g in noans if g not in main and (maxgid is None or g < maxgid)]
cut = shots if maxgid is None else maxgid
if todo:
    cut = min(todo)                                  # shots are processed in order: use the finished prefix
ids = [g for g in noans if g < cut]
assert all(g in main for g in ids)
nguess = len(main[ids[0]]["unsat"])
print(f"=== {code} p={p} seed {seed}: record set of {shots:,} shots ({'LEAN' if R.lean else 'full'}); scored on shots 0..{cut - 1} "
      f"({cut:,} shots); no-answer shots there: {len(ids)}; failed guesses per shot: {nguess}")
print(f"unsatisfied checks: best failed guess median {np.median([main[g]['unsat'].min() for g in ids])}, "
      f"typical failed guess median {np.median([np.median(main[g]['unsat']) for g in ids])}")


def fin(g, L, Rm, Rr):
    """Lowest-cost finished answer of shot g using at most Rr rounds. Returns
    (class or None, runs, steps, longest chain). No truth."""
    best, runs, steps, longest = None, 0, 0, 0
    for j, (ok, st, cls, cost, key) in enumerate(main[g]["cfg"][(L, Rm)]):
        h = st[:Rr]
        runs += len(h)
        steps += sum(h)
        longest = max(longest, sum(h))
        if ok and len(st) <= Rr and (best is None or cost < best[0]):
            best = (cost, cls)
    return (None if best is None else best[1]), runs, steps, longest


def score(get_cls, sel):
    ans = right = 0
    ok = {}
    for g in sel:
        c = get_cls(g)
        ans += c is not None
        ok[g] = c is not None and c == int(true[g])
        right += ok[g]
    return ans, right, ok


summary = dict(code=code, p=p, shots=shots, seed=seed, scored_shots=cut, noans=len(ids), lean=bool(R.lean), rows={})
base_serial = R.fail_serial[:cut]
base_mc = None if R.lean else R.fail_mincost[:cut]
print(f"BP-SF on these shots: {int(base_serial.sum())} failures (repository rule)"
      + ("" if R.lean else f", {int(base_mc.sum())} (lowest-cost retry)") + f"; hard shots {int((R.hard_ids < cut).sum())}")
# serial-machine work of BP-SF (exact on lean records too): first attempt + retries up to the first converged one
ser = R.t1[:cut].astype(float).copy()
for g in R.hard_ids:
    if g < cut:
        tr = R.hard[int(g)]["trials"]
        k = next((i for i, t in enumerate(tr) if t["ok"]), len(tr) - 1)
        ser[g] += sum(t["steps"] for t in tr[:k + 1])
print(f"BP-SF serial-machine work (stop at the first converged retry): {ser.mean():.1f} steps per shot"
      + ("" if R.lean else f"; parallel model (all retries always run): {R.work()['runs']:.2f} runs, {R.work()['steps']:.1f} steps, "
         f"wait {R.work()['wait_mean']:.2f}  [whole set]"))

print("\n--- whole decoder (all scored shots), rescue only on no-answer shots; lowest-cost finished answer ---")
for label, L, Rm, Rr in (("L100, 3 rounds (headline)", 100, 3, 3), ("L100, 1 round", 100, 3, 1), ("L100, 2 rounds", 100, 3, 2),
                         ("L20, 5 rounds (cheap)", 20, 5, 5)):
    res = {g: fin(g, L, Rm, Rr) for g in ids}
    ans, right, _ = score(lambda g: res[g][0], ids)
    runs = sum(r[1] for r in res.values())
    steps = sum(r[2] for r in res.values())
    wait = sum(r[3] for r in res.values())
    print(f"FINISH all {nguess} guesses, {label}: answered {ans}, right {right}, wrong {ans - right} of {len(ids)} | extra per shot (all shots): "
          f"{runs / cut:+.3f} runs, {steps / cut:+.1f} steps, mean wait {wait / cut:+.2f} | per no-answer shot: {runs / len(ids):.0f} runs, "
          f"{steps / len(ids):.0f} steps, longest chain mean {wait / len(ids):.0f}, max {max(r[3] for r in res.values())}")
    for bname, base in (("repository BP-SF", base_serial), ("lowest-cost BP-SF", base_mc)):
        if base is None:
            continue
        fail = base.copy()
        for g in ids:
            fail[g] = res[g][0] is None or res[g][0] != int(true[g])
        variant = ("SAFEST" if bname.startswith("repo") else "BEST") + f" ({bname} + rescue {label})"
        for cname, cbase in (("repository BP-SF", base_serial), ("lowest-cost BP-SF", base_mc)):
            if cbase is None:
                continue
            c = lab.compare(fail, cbase, d, ("   " + variant)[:66].ljust(66), cname)
            summary["rows"][f"{variant} vs {cname}"] = dict(c, extra_runs=runs / cut, extra_steps=steps / cut, extra_wait=wait / cut,
                                                             answered=ans, right=right)

# ------------------------------------------------------------------ controls
print("\n--- controls on the no-answer shots (lowest-cost pick); steps = extra BP steps per no-answer shot ---")


def wave_ctl(ws):
    def f(g):
        conv = [(cost, cls) for w in ws for ok, st, cls, cost in waves[g]["waves"][w] if ok]
        return min(conv)[1] if conv else None
    return f


def pat_ctl(T):
    def f(g):
        conv = [(cost, cls) for ok, st, cls, cost in pat[g]["patience"] if ok and st <= T]
        return min(conv)[1] if conv else None
    return f


def table(sel, rows):
    out = {}
    print(f"   {'method':<44}{'answered':>9}{'right':>7}{'wrong':>7}{'steps':>10}   (on {len(sel)} no-answer shots)")
    for name, f, steps in rows:
        ans, right, ok = score(f, sel)
        out[name] = ok
        print(f"   {name:<44}{ans:>9}{right:>7}{ans - right:>7}{steps:>10.0f}")
        summary["rows"].setdefault("controls", {})[f"{name} [n={len(sel)}]"] = dict(answered=ans, right=right, steps=steps)
    return out


def paired(ok, pairs):
    for a, b in pairs:
        if a not in ok or b not in ok:
            continue
        oa = sum(ok[a][g] and not ok[b][g] for g in ok[a])
        ob = sum(ok[b][g] and not ok[a][g] for g in ok[a])
        pv = lab.mcnemar(oa, ob)
        print(f"   paired: {a} {sum(ok[a].values())} right vs {b} {sum(ok[b].values())} right: only first {oa}, only second {ob}, p = {pv:.3g}")
        summary["rows"].setdefault("paired", {})[f"{a} vs {b} [n={len(ok[a])}]"] = dict(a=sum(ok[a].values()), b=sum(ok[b].values()),
                                                                                         only_a=oa, only_b=ob, p=pv)


def fin_rows(sel):
    rows = []
    for name, L, Rm, Rr in (("FINISH L100 R1", 100, 3, 1), ("FINISH L100 R2", 100, 3, 2), ("FINISH L100 R3", 100, 3, 3),
                            ("FINISH L20 R5", 20, 5, 5), ("FINISH L20 R3", 20, 5, 3)):
        rows.append((name, (lambda g, L=L, Rm=Rm, Rr=Rr: fin(g, L, Rm, Rr)[0]), np.mean([fin(g, L, Rm, Rr)[2] for g in sel])))
    return rows


osd_row = ("plain OSD-0 (first attempt's beliefs)", lambda g: None if main[g]["osd0"] is None else main[g]["osd0"][0], 0)
sel_w = [g for g in ids if g in waves]
if sel_w:
    rows = fin_rows(sel_w) + [osd_row]
    for ws in ((2,), (2, 3), (2, 3, 4)):
        rows.append((f"MORE RETRIES: {len(ws)} more wave(s) of 100", wave_ctl(ws),
                     np.mean([sum(st for w in ws for ok, st, cls, cost in waves[g]["waves"][w]) for g in sel_w])))
    ok = table(sel_w, rows)
    paired(ok, [("FINISH L100 R1", "MORE RETRIES: 1 more wave(s) of 100"), ("FINISH L20 R5", "MORE RETRIES: 1 more wave(s) of 100"),
                ("FINISH L100 R2", "MORE RETRIES: 2 more wave(s) of 100"), ("FINISH L20 R5", "MORE RETRIES: 2 more wave(s) of 100"),
                ("FINISH L100 R3", "MORE RETRIES: 3 more wave(s) of 100"), ("FINISH L20 R5", "MORE RETRIES: 3 more wave(s) of 100"),
                ("FINISH L100 R3", "plain OSD-0 (first attempt's beliefs)"), ("FINISH L100 R1", "plain OSD-0 (first attempt's beliefs)"),
                ("FINISH L20 R5", "plain OSD-0 (first attempt's beliefs)")])
else:
    ok = table(ids, fin_rows(ids) + [osd_row])
    paired(ok, [("FINISH L100 R3", "plain OSD-0 (first attempt's beliefs)"), ("FINISH L100 R1", "plain OSD-0 (first attempt's beliefs)"),
                ("FINISH L20 R5", "plain OSD-0 (first attempt's beliefs)")])
sel_p = [g for g in ids if g in pat]
if sel_p:
    print()
    rows = fin_rows(sel_p)
    for T in (200, 300, 400):
        rows.append((f"PATIENCE: same {nguess} runs, {T} steps", pat_ctl(T),
                     np.mean([sum(min(st, T) - 100 for ok, st, cls, cost in pat[g]["patience"]) for g in sel_p])))
    ok = table(sel_p, rows)
    paired(ok, [("FINISH L100 R1", f"PATIENCE: same {nguess} runs, 200 steps"), ("FINISH L20 R5", f"PATIENCE: same {nguess} runs, 200 steps"),
                ("FINISH L100 R2", f"PATIENCE: same {nguess} runs, 300 steps"), ("FINISH L100 R3", f"PATIENCE: same {nguess} runs, 400 steps"),
                ("FINISH L20 R5", f"PATIENCE: same {nguess} runs, 400 steps")])
tag = f"{code}_p{p}_s{seed}"
with open(ROOT + f"/rescue/finish/verify/out/summary_{tag}.json", "w") as f:
    json.dump(summary, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
