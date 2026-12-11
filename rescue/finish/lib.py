"""Shared helpers for the FINISH analysis scripts.

The decoding decisions (which answers exist, which one is picked, how much
work it took) are computed WITHOUT the truth. The truth (R.true_cls) is used
only in the functions whose name starts with 'score'.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os
import pickle
import sys

import numpy as np

sys.path.insert(0, ROOT)
import lab  # noqa: E402

OUT = ROOT + "/rescue/finish/out"
SETS = {"108": (0.003, 40000), "144": (0.003, 20000), "72": (0.003, 150000), "72b": (0.002, 300000)}
SEED = int(os.environ.get("FINISH_SEED", "1"))      # which record set seed the files belong to
TAG = "" if SEED == 1 else f"_s{SEED}"


def parse_set(arg):
    """'108' / '144' / '72' / '72b' (the development sets), or CODE:P:SHOTS for
    any other record set, e.g. 108:0.004:12000. The seed comes from the
    environment variable FINISH_SEED (default 1). Returns (code, p, shots)."""
    if ":" in arg:
        code, p, shots = arg.split(":")
        return code, float(p), int(shots)
    return arg.rstrip("b"), SETS[arg][0], SETS[arg][1]


def load(kind, code, p):
    path = f"{OUT}/{kind}_{code}_p{p}{TAG}.pkl"
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_parts(kind, code, p):
    """Like load(), but also accepts a job that was run in slices
    (files KIND_CODE_pP.pkl.fromAnB). Returns a list sorted by shot, or None."""
    import glob
    whole = load(kind, code, p)
    if whole is not None:
        return whole
    res = []
    for path in sorted(glob.glob(f"{OUT}/{kind}_{code}_p{p}{TAG}.pkl.from*")):
        if path.endswith((".tmp", ".part")):
            continue
        with open(path, "rb") as f:
            res += pickle.load(f)
    return sorted(res, key=lambda r: r["gid"]) or None


def by_gid(lst):
    return {} if lst is None else {int(x["gid"]): x for x in lst}


# ---------------------------------------------------------------- FINISH answers
def ranked(shot, K=None):
    """Indices of the shot's failed guesses, fewest unsatisfied checks first
    (ties: BP-SF's own order). K = None keeps all."""
    order = [j for j in np.argsort(shot["unsat"], kind="stable") if not shot["ok"][j]]
    return order if K is None else order[:K]


def answers(shot, L, R, K=None, only=None):
    """Answers FINISH produces for one shot with step limit L and at most R
    rounds, finishing the K best failed guesses (or the guesses listed in
    'only'). Each answer: dict(j, cls, cost, rounds, steps, unsat)."""
    res = []
    for j in (ranked(shot, K) if only is None else only):
        c = shot["chains"][L][j]
        if c is not None and c["ok"] and len(c["hist"]) <= R:
            res.append(dict(j=int(j), cls=int(c["cls"]), cost=float(c["cost"]), rounds=len(c["hist"]),
                            steps=int(sum(h[0] for h in c["hist"])), unsat=int(shot["unsat"][j]),
                            key=hash(c["sol"].tobytes())))
    return res


def chain_work(shot, L, R, K=None, only=None):
    """BP work of those FINISH chains: (runs, steps, steps of the longest chain)."""
    runs = steps = longest = 0
    for j in (ranked(shot, K) if only is None else only):
        c = shot["chains"][L][j]
        if c is None:
            continue
        st = [h[0] for h in c["hist"][:R]]
        runs += len(st)
        steps += sum(st)
        longest = max(longest, sum(st))
    return runs, steps, longest


def pick(ans, rule="cost"):
    """Choose one answer. No truth involved."""
    if not ans:
        return None
    if rule == "cost":                      # lowest cost = most likely set of faults
        return min(ans, key=lambda a: (a["cost"], a["j"]))
    if rule == "rounds":                    # fewest rounds (ties: fewest BP steps)
        return min(ans, key=lambda a: (a["rounds"], a["steps"], a["j"]))
    if rule == "steps":                     # first to finish on parallel hardware
        return min(ans, key=lambda a: (a["steps"], a["j"]))
    if rule == "unsat":                     # the guess that was closest to an answer
        return min(ans, key=lambda a: (a["unsat"], a["j"]))
    if rule == "vote":                      # most common class (ties: lowest cost)
        votes = {}
        for a in ans:
            votes.setdefault(a["cls"], []).append(a)
        top = max(votes.values(), key=lambda v: (len(v), -min(a["cost"] for a in v)))
        return min(top, key=lambda a: a["cost"])
    if rule == "stage":                     # stop at the first round that gives any answer,
        return min(ans, key=lambda a: (a["rounds"], a["cost"], a["j"]))   # lowest cost within it
    if rule == "like":                      # class with the largest summed probability
        tot = {}                            # over DISTINCT answers (duplicates count once)
        for a in {a["key"]: a for a in ans}.values():
            tot.setdefault(a["cls"], []).append(-a["cost"])
        best = max(tot, key=lambda c: np.logaddexp.reduce(tot[c]))
        return min((a for a in ans if a["cls"] == best), key=lambda a: a["cost"])
    raise ValueError(rule)


def staged_work(shot, L, R, K=None, only=None):
    """Work when all chains advance round by round and everything stops after
    the first round in which at least one chain converged (rule 'stage')."""
    ans = answers(shot, L, R, K, only)
    return chain_work(shot, L, min(a["rounds"] for a in ans) if ans else R, K, only)


# ---------------------------------------------------------------- scoring (truth)
def score_rescue(R, main, L, Rr, K=None, rule="cost", only=None):
    """Count answered / right / wrong on the no-answer shots and the mean work."""
    n = ans_n = right = 0
    runs = steps = wait = 0.0
    for shot in main:
        n += 1
        a = pick(answers(shot, L, Rr, K, only), rule)
        w = (staged_work if rule == "stage" else chain_work)(shot, L, Rr, K, only)
        runs, steps, wait = runs + w[0], steps + w[1], wait + w[2]
        if a is not None:
            ans_n += 1
            right += int(a["cls"] == int(R.true_cls[shot["gid"]]))
    return dict(n=n, answered=ans_n, right=right, wrong=ans_n - right,
                runs=runs / max(n, 1), steps=steps / max(n, 1), wait=wait / max(n, 1))


def fmt(d):
    return (f"{d['answered']:>4} answered {d['right']:>4} right {d['wrong']:>3} wrong | "
            f"per no-answer shot: {d['runs']:>6.1f} runs {d['steps']:>8.0f} steps, longest chain {d['wait']:>5.0f}")
