#!/bin/bash
# Reference lane: reproduce every number of the summary tables (rescue/reference/out/summary_*.txt).
#   bash rescue/reference/run_all.sh            (cached development sets, p = 0.003, seed 1)
# Another record set (one code at a time), for example:
#   REF_P=0.004 REF_SHOTS=12000 REF_SEED=1 REF_OUT=$PWD/rescue/reference/out_108_p0.004 \
#       CODES=108 bash rescue/reference/run_all.sh
# Uses at most 2 processes. About 45 minutes of wall time on the development sets.
cd "$(dirname "$0")/../.."          # repository root
export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs
PY=${PY:-python}
D=rescue/reference
for code in ${CODES:-108 144}; do
  # 1. BP-OSD as the authors ran it (BP 1000 steps + OSD-CS order 10), EVERY shot, two halves in parallel
  $PY $D/bposd.py $code 1000 0 2 all & $PY $D/bposd.py $code 1000 1 2 all & wait
  # 1b. BP 100 steps + OSD-0 / OSD-10 on BP-SF's no-answer shots only (for the hybrid "BP-SF, then OSD")
  $PY $D/bposd.py $code 100 0 1 noans
  # 2. BP-SF with more of its own effort on the no-answer shots (waves 2-3, 200/400-step limit), then waves 4-5
  $PY $D/more_effort.py $code 0 2 & $PY $D/more_effort.py $code 1 2 & wait
  if [ "$code" = 108 ]; then $PY $D/waves_extra.py $code 4 5; fi
  # 3. exact minimum-cost answers (integer programming, 60 s limit) for the first no-answer shots
  if [ "$code" = 108 ]; then $PY $D/milp_try.py $code 0 4 60; $PY $D/milp_try.py $code 4 63 60
  else $PY $D/milp_try.py $code 0 8 60; fi
  # 4. the table
  $PY $D/summary.py $code | tee ${REF_OUT:-$D/out}/summary_$code.txt
done
