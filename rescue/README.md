# `rescue/`: experiments and commands

All commands are run from the repository root after the setup described in the main README:

```bash
export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs:$PWD/rescue/dmem
```

`rescue/stubs/cudaq_qec.py` is a minimal stand-in that lets the upstream `mybp.py` be imported
without NVIDIA's `cudaq-qec`. Omit `rescue/stubs` from `PYTHONPATH` if the real library is
installed.

## Contents

| Folder | Contents |
|---|---|
| `finish/` | **Rescue A (residual decoding).** `core.py` implements the method, `run.py` performs the decoding runs, the `*_report.py` scripts score them. Logs and summaries are in `out/`. |
| `finish/verify/` | Independent second implementation of Rescue A, evaluated on fresh shots. |
| `votesolve/` | **Rescue B (vote-ordered OSD).** `votesolve.py` is the main script and `vs_lib.py` the solver; the remaining `vs_*.py` files are ablations and side studies. Logs are stored next to the scripts. |
| `votesolve/verify/` | Independent second implementation of Rescue B (`vv_lib.py`), evaluated on fresh shots and at additional error rates. |
| `dmem/` | Comparison with Relay-BP and with BP-SF with DMem-BP trials, including all `[[288,12,18]]` runs. `dmembp.pyx` is the BP engine (optional memory, flooding or serial schedule), `newsf.py` contains the decoders and both rescue stages, `run_compare.py` runs and scores them, `check_relay_official.py` validates the Relay-BP re-implementation against the official `relay-bp` package. |
| `reference/` | Baselines on the same shots: BP-OSD, BP-SF with additional trials or iterations, and exact minimum-weight decoding by integer programming (uses `mw_exact.py` in the repository root). |
| `scouts/` | Preliminary experiments for both rescue stages, with logs. |
| `build288.py` | Builds a shot record of the reference BP-SF decoder on `[[288,12,18]]`. |
| `stubs/` | The `cudaq_qec` stand-in. |

In every script the decoders receive the syndrome only. The true error is read in a single
place, after decoding, to count logical errors.

## Commands

```bash
# BP engine against the ldpc library and against the reference BP-SF decoder
python rescue/dmem/check_engine.py 144 0.003 200
python rescue/dmem/check_serial.py 288 0.003 6000 1 120      # requires the record built by build288.py

# Relay-BP re-implementation against the official relay-bp package
#   exact: identical shots and memory strengths in both decoders, compared shot by shot
#   stats: the official decoder on the shots of a run_compare.py run (same CODE P SHOTS SEED)
python rescue/dmem/check_relay_official.py exact 144 0.003 2000 31
python rescue/dmem/check_relay_official.py stats 288 0.004 6000 f13 2

# full comparison: CODE P SHOTS SEED PROCS [MAXSHOTS] [relay|new|both|orig|all]
# SEED "f13" samples fresh shots with seed 13; a plain number selects a recorded shot set
python rescue/dmem/run_compare.py 288 0.004 6000 f13 4 6000 all
python rescue/dmem/run_compare.py 144 0.003 20000 1 1 20000 both

# Rescue B on a shot record of the reference BP-SF decoder (built and cached in data/ on first use)
python rescue/votesolve/votesolve.py 108 0.003 40000 1

# Rescue A: decoding runs, then the reports
python rescue/finish/run.py main 108 0.003 40000
bash rescue/finish/report_all.sh 108
```

The large runs take hours on a few CPU cores. The 6,000-shot `[[288,12,18]]` comparison takes
about one hour on four cores; building a 40,000-shot record with the reference decoder takes
longer.

## Files not tracked

Recorded shots (`data/`), caches and per-shot result files (`*.pkl`, `*.npy`, `*.npz`) are
excluded because of their size; the scripts regenerate them.

Some logs refer to a folder named `ideas/`, the former name of this folder. The logs are kept
as produced.
