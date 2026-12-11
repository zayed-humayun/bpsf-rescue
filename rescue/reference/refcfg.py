"""Which record set the reference-lane scripts work on.

Default: the cached development sets, p = 0.003, seed 1 (108: 40000 shots,
144: 20000 shots), outputs in rescue/reference/out/.
To point every script at another record set, set environment variables:

    REF_P=0.004 REF_SHOTS=12000 REF_SEED=1 REF_OUT=/some/new/folder python rescue/reference/bposd.py 108 1000 0 1 all

(use a different REF_OUT for every record set: file names carry only the code).
"""
import os as _os

ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))

import os

SHOTS = {"108": 40000, "144": 20000}


def cfg(code):
    p = float(os.environ.get("REF_P", "0.003"))
    seed = int(os.environ.get("REF_SEED", "1"))
    shots = int(os.environ.get("REF_SHOTS", SHOTS.get(code, 0)))
    out = os.environ.get("REF_OUT", ROOT + "/rescue/reference/out")
    os.makedirs(out, exist_ok=True)
    return p, shots, seed, out
