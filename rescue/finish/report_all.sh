#!/bin/bash
# Rebuild every table from the files in rescue/finish/out/ (light: one process, about a minute per record set).
#   rescue/finish/report_all.sh            the four development sets
#   rescue/finish/report_all.sh 108:0.004:12000     another record set (CODE:P:SHOTS; seed from FINISH_SEED)
cd "$(dirname "$0")/../.."          # repository root
export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs
PY=${PY:-python}
SETS=${@:-108 144 72 72b}
for s in $SETS; do
  tag=$(echo $s | tr ':' '_')
  $PY rescue/finish/rescue_report.py   $s > rescue/finish/out/rescue_$tag.log 2>&1
  $PY rescue/finish/schedule_report.py $s > rescue/finish/out/schedule_$tag.log 2>&1
  echo "$s: rescue_$tag.log schedule_$tag.log written"
done
$PY rescue/finish/collect.py > rescue/finish/out/tables.log 2>&1
