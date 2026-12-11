"""Print the whole-decoder tables (all record sets) from the summary files
written by schedule_report.py.

    python rescue/finish/collect.py [KEY ...]
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import json
import os
import sys

OUT = ROOT + "/rescue/finish/out"
keys = sys.argv[1:] or ["safe_serial_100_3_all_cost", "safe_mincost_100_3_all_cost", "early_return_100_1",
                        "early_return_serial_100_1", "pool_100_1"]
for name in ("108", "144", "72", "72b"):
    path = f"{OUT}/summary_{name}.json"
    if not os.path.exists(path):
        print(name, "not ready")
        continue
    S = json.load(open(path))
    w = S["work"]
    print(f"\n=== {S['code']} p={S['p']}, {S['shots']:,} shots (hard {S['hard']}, no-answer {S['noans']}); "
          f"BP-SF work {w['runs']:.2f} runs, {w['steps']:.1f} steps, wait {w['wait_mean']:.2f}")
    for k in ["bpsf", "bpsf_mincost"] + keys:
        r = S["rows"].get(k)
        if r is None:
            print(f"  {k}: missing")
            continue
        print(f"  {k:<32} fails {r['new_fail']:>5} | vs repo {r['base_serial']:>5}: fixed {r['fixed']:>4} broken {r['broken']:>4} "
              f"p={r['p']:.3g} | vs mincost {r['base_mincost']:>5}: fixed {r['fixed_mc']:>4} broken {r['broken_mc']:>4} p={r['p_mc']:.3g} | "
              f"extra runs {r['extra_runs']:+.3f} steps {r['extra_steps']:+.1f} wait {r['extra_wait']:+.2f} "
              f"(p99.9 {r['wait_p999']:.0f}, max {r['wait_max']:.0f}) | serial extra runs {r['serial_extra_runs']:+.3f} "
              f"steps {r['serial_extra_steps']:+.1f}")
