# `rescue/` — what is where, and how to run it

Run everything from the repository root, after the setup in the main README:

```bash
export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs:$PWD/rescue/dmem
```

`rescue/stubs/cudaq_qec.py` is a small stand-in so that the authors' `mybp.py` can be
imported without NVIDIA's `cudaq-qec`. Leave `rescue/stubs` out of `PYTHONPATH` if you have
the real library installed.

## Folders

| Folder | What it is |
|---|---|
| `scouts/` | The first small experiments for both rescues, with their logs. |
| `finish/` | **Rescue A (finish)**: `core.py` is the method; `run.py` does the heavy runs; the `*_report.py` scripts score them. `out/` holds the result logs and summaries. |
| `finish/verify/` | Rescue A written a second time, separately, and re-run on fresh shots. |
| `votesolve/` | **Rescue B (vote solve)**: `votesolve.py` is the main script, `vs_lib.py` the solver; the other `vs_*.py` files are controls and side studies. Logs sit next to the scripts. |
| `votesolve/verify/` | Rescue B written a second time (`vv_lib.py`), re-run on fresh shots and at other noise levels. |
| `reference/` | Baselines on the same shots: BP-OSD, BP-SF with more retries or more steps, and exact minimum-cost answers (integer programming, uses `mw_exact.py` in the root). |
| `dmem/` | The comparison with Relay-BP and the newer BP-SF, and the 288-qubit runs. `dmembp.pyx` is a fast BP engine (with optional memory, flooding or serial schedule), `newsf.py` holds the decoders and both rescues, `run_compare.py` runs and scores everything. |
| `build288.py` | Builds a record of the authors' own BP-SF on the 288-qubit code. |
| `stubs/` | The `cudaq_qec` stand-in. |

## Rule kept in every script

Decoders only ever see the syndrome. The true error is read in one place per script, at the
end, to count failures.

## Main commands

```bash
# checks of the BP engine against the ldpc library and against the authors' decoder
python rescue/dmem/check_engine.py 144 0.003 200
python rescue/dmem/check_serial.py 288 0.003 6000 1 120      # needs the record built by build288.py

# everything on fresh shots: CODE P SHOTS SEED PROCS [MAXSHOTS] [relay|new|both|orig|all]
# ("f13" = fresh shots with seed 13; a plain number = the shots of a lab record)
python rescue/dmem/run_compare.py 288 0.004 6000 f13 4 6000 all
python rescue/dmem/run_compare.py 144 0.003 20000 1 1 20000 both

# rescue B on a record of the authors' BP-SF (the record is built and cached in data/ on first use)
python rescue/votesolve/votesolve.py 108 0.003 40000 1

# rescue A: heavy runs, then the reports
python rescue/finish/run.py main 108 0.003 40000
bash rescue/finish/report_all.sh 108
```

The big runs take hours on a few CPU cores (the 6,000-shot 288 run above: one hour on four
cores; building a 40,000-shot record with the authors' decoder: longer).

## Not in the repository

Recorded shots (`data/`), caches and per-shot result files (`*.pkl`, `*.npy`, `*.npz`) are
left out because they are large. The scripts rebuild them.

A few logs mention a folder called `ideas/`: that was this folder's name when they were
written. The logs are kept as they came out.
