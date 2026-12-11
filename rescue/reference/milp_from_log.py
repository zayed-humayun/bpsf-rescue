"""Turn the log of a milp_try.py run that was STOPPED EARLY into the .npz that
summary.py reads (a finished run writes its own .npz).

    python rescue/reference/milp_from_log.py CODE LOGFILE OUTNAME

The log has, per solved shot: shot id, seconds, proven optimal, cost and
whether the answer was in the right class (scored by milp_try.py). The class
itself is not in the log, so the 'cls' column written here is only a
right/wrong marker for SCORING: the true class if the log says 'right',
-1 otherwise. Nothing here feeds a decoder.
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import re
import sys

import numpy as np

sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/rescue/reference")
import lab  # noqa: E402
import refcfg  # noqa: E402

code, log, outname = sys.argv[1:4]
p, shots, seed, OUT = refcfg.cfg(code)
R = lab.records(code, p, shots=shots, seed=seed)
pat = re.compile(r"^shot (\d+):\s+([\d.]+) s\s+proven optimal (True|False)\s+cost ([\d.]+) .*right class (True|False)")
rows = []
for line in open(log):
    m = pat.match(line)
    if m:
        g = int(m.group(1))
        rows.append((g, float(m.group(2)), True, m.group(3) == "True",
                     int(R.true_cls[g]) if m.group(5) == "True" else -1, float(m.group(4))))
a = np.array(rows, dtype=float)
np.savez(f"{OUT}/{outname}.npz", ids=a[:, 0].astype(int), wall=a[:, 1], found=a[:, 2].astype(bool),
         proven=a[:, 3].astype(bool), cls=a[:, 4].astype(int), cost=a[:, 5])
print(f"{outname}: {len(rows)} shots from {log}")
