# BP-SF Rescue: Recovering Non-Convergent Shots from Discarded BP-SF Trials

BP-SF [1] decodes quantum LDPC codes with belief propagation alone. When the initial BP run
does not converge, it launches 100 syndrome-flip trials in parallel and returns the first one
that converges. If no trial converges, the shot is a decoding failure and the output of all
101 BP runs is discarded. On the larger bivariate bicycle (BB) codes, these non-convergent
shots account for nearly all of BP-SF's logical errors.

This repository adds two post-processing stages that recover a valid correction from the
discarded runs, and evaluates them against Relay-BP [3] under circuit-level noise.

| `[[288,12,18]]` BB code, p = 0.004, 8,000 shots | Logical errors |
|---|---:|
| BP-SF | 41 |
| BP-SF + rescue (this work) | **1** |
| Relay-BP (official implementation) | 0–4 |

[Method](#method) · [Results](#results) · [Validation](#validation) ·
[Limitations](#limitations) · [Getting started](#getting-started) ·
[Repository structure](#repository-structure) · [References](#references)

---

## Method

### Background: the failure mode of BP-SF

For each shot, BP-SF proceeds as follows:

1. Run min-sum BP for up to 100 iterations. If it converges, return the result.
2. Otherwise, select the 50 most frequently oscillating bits. Each of 100 trials flips a
   random subset of these candidates (weight 1–10), updates the syndrome accordingly, and
   re-runs BP. All trials run in parallel.
3. Return the first trial that converges. **If none converges, no correction is returned.**

Non-convergent shots dominate the logical error count as the code grows:

| Code | Logical errors (BP-SF) | Non-convergent shots among them |
|---|---:|---:|
| `[[108,8,10]]`, p = 0.003 | 156 | 134 |
| `[[144,12,12]]`, p = 0.003 | 47 | 40 |
| `[[288,12,18]]`, p = 0.004 | 41 | 41 |

A BP run that fails to converge still ends with a hard decision that satisfies almost all
checks. Both rescue stages exploit these hard decisions.

### The two rescue stages

| | Rescue A: residual decoding | Rescue B: vote-ordered OSD |
|---|---|---|
| **Input** | the hard decision of each failed run, taken separately | the hard decisions of all failed runs, taken jointly |
| **Procedure** | Compute the residual syndrome of the hard decision and decode it with min-sum BP (up to 3 rounds). Return the minimum-weight correction among those that converge. | Count, for every fault, the number of failed runs that include it. Use these vote counts as the reliability ordering for OSD-0, followed by an exhaustive order-1 sweep. Return the minimum-weight candidate. |
| **Requires** | BP only | one Gaussian elimination over GF(2) |
| **Overhead per non-convergent shot** | ≈ 29,000 BP iterations | ≈ 2.5 s on `[[288,12,18]]` (unoptimised NumPy) |

Both stages are invoked only when every trial fails, which happens in 0.2–2% of shots at the
error rates tested. All other shots are decoded exactly as by BP-SF.

---

## Results

All tables report **logical error counts**; lower is better. The experiments are memory
experiments on BB codes with d rounds of syndrome extraction under circuit-level noise of
strength p, generated with the circuit builder of the BP-SF repository and sampled with Stim.

### 1. `[[288,12,18]]`, p = 0.004, 8,000 shots

| Decoder | Baseline | + Rescue A | + Rescue B |
|---|---:|---:|---:|
| BP-SF [1] | 41 | 5 | **1** |
| BP-SF with DMem-BP trials [2] | 177 | 26 | **1** |
| Relay-BP [3], S = 1 | 2–4 | | |
| Relay-BP [3], S = 5 | 0–1 | | |

### 2. `[[144,12,12]]`, p = 0.003, 20,000 shots

| Decoder | Baseline | + Rescue A | + Rescue B |
|---|---:|---:|---:|
| BP-SF [1] | 45 | 10 | **8** |
| BP-SF with DMem-BP trials [2] | 18 | 17 | 14 |
| Relay-BP [3], S = 1 | 12 | | |
| Relay-BP [3], S = 5 | 5–6 | | |

A second, independent set of 20,000 shots is consistent with these numbers: BP-SF with
DMem-BP trials 25 → 20 (A) / 19 (B); Relay-BP 17–23 (S = 1) and 10 (S = 5).

### 3. Reference BP-SF implementation, p = 0.003

| Code | Shots | BP-SF | + Rescue A | + Rescue B |
|---|---:|---:|---:|---:|
| `[[72,12,6]]` | 150,000 | 2605 | 2479 | 2445 |
| `[[108,8,10]]` | 40,000 | 156 | 73 | 39 |
| `[[144,12,12]]` | 20,000 | 47 | 12 | 13 |

### 4. Ablations

Same shots as Table 1. Each row replaces Rescue B on the non-convergent shots.

| Treatment of non-convergent shots | BP-SF [1] | BP-SF with DMem-BP trials [2] |
|---|---:|---:|
| None | 41 | 177 |
| Additional trials (300 / 500) | 19 | 45 |
| Same solve, ordered by the posteriors of a single BP run | 8 | 22 |
| Vote-ordered OSD-0 without the order-1 sweep | 10 | 10 |
| **Rescue B** | **1** | **1** |

### Summary of findings

- **The rescue stages reduce the logical error count of BP-SF, increasingly so for larger
  codes:** by 5–6% on `[[72,12,6]]`, 53–75% on `[[108,8,10]]`, 72–75% on `[[144,12,12]]`
  (Table 3) and 88–98% on `[[288,12,18]]` (Table 1).
- **On `[[288,12,18]]`, BP-SF with Rescue B performs on par with Relay-BP** (1 logical error
  against 0–4 in 8,000 shots). The two are not distinguishable at this sample size.
- **On `[[144,12,12]]`, Relay-BP with S = 5 remains ahead.** Part of BP-SF's logical errors
  on this code are trials that converge to the wrong logical class. The rescue stages act only
  on non-convergent shots and cannot correct these.
- **The vote ordering is essential.** The same solve ordered by the posteriors of a single BP
  run is markedly worse, and spending the effort on additional trials is worse still.

**Notes.** Relay-BP is the official `relay-bp` package run on the same shots; S is the number
of solutions collected before the lowest-weight one is returned, and ranges span the two
check-message scaling settings (none, and 1 − 2⁻ᵗ). In Tables 1, 2 and 4, BP-SF [1] is a port
of the reference decoder to a faster engine and BP-SF with DMem-BP trials [2] is a
re-implementation from the paper; see [Validation](#validation) and
[Limitations](#limitations). Table 3 uses the reference implementation directly.

---

## Validation

| Component | Reference | Outcome |
|---|---|---|
| Relay-BP re-implementation | official `relay-bp` package, identical shots and memory strengths | identical corrections and iteration counts on 2,000 of 2,000 shots (`[[144,12,12]]`) and 300 of 300 (`[[288,12,18]]`) |
| Port of BP-SF | reference implementation [1] | identical BP output on 120 of 120 shots under a fixed schedule; 45 against 47 logical errors on `[[144,12,12]]` |
| BP engine | `ldpc` library | identical output on 197–199 of 200 shots; the remainder diverge through floating-point rounding late in the run |
| Rescue A and Rescue B | independent second implementations | re-evaluated on fresh shots and at additional error rates |
| Scoring | | decoders receive the syndrome only; the true error is read once, after decoding, to count logical errors |

Relay-BP was first re-implemented from the paper and then compared with the official package.
For the bit-exact comparison the engine evaluates its floating-point operations in the same
order as the official code (`ibm=True`). In its default mode the algorithm is the same but
rounding differs, so individual hard shots may follow a different trajectory. The logical
error counts remain in agreement: on 40,000 shots of `[[144,12,12]]`, 36 against 35 (S = 1)
and 17 against 16 (S = 5).

---

## Limitations

- **BP-SF with DMem-BP trials is a re-implementation.** The code of [2] has not been released.
  Its BP core is the engine validated against the official Relay-BP package, but the trial
  construction could not be verified. It performs worse than BP-SF [1] on `[[288,12,18]]`
  (177 against 41 logical errors), which may be an artefact of the re-implementation.
- **BP-SF in Tables 1, 2 and 4 is a port,** validated against the reference implementation
  but not identical to it.
- **A single error rate on `[[288,12,18]]`.** At p = 0.003, logical errors are too rare for a
  comparison (2 in 6,000 shots).
- **Small sample sizes.** Most comparisons rest on tens of logical errors.
- **Overhead.** Rescue B requires Gaussian elimination, the kind of step BP-SF was designed
  to avoid. Rescue A uses BP only but adds many iterations. No GPU timing was performed.
- **Small codes.** A rescued correction can itself be a logical error: about a quarter of
  Rescue A's corrections on `[[108,8,10]]` (30 of 113) and most on `[[72,12,6]]` (222 of 348).
  The gain on small codes is correspondingly small.

---

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# build the two Cython extensions: the BP-SF authors' BP decoder and this project's BP engine
(cd minimal_bp_decoder && PYTHONPATH=./src_python python setup.py build_ext --inplace)
(cd rescue/dmem && python setup.py build_ext --inplace)

export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs:$PWD/rescue/dmem
```

A short end-to-end run (under one minute) on 400 fresh shots of `[[144,12,12]]`, covering both
BP-SF variants, both rescue stages, the ablations and the Relay-BP re-implementation:

```bash
python rescue/dmem/run_compare.py 144 0.003 400 f7 2 400 all
```

The remaining commands are documented in [`rescue/README.md`](rescue/README.md).
The first build regenerates `_bp_decoder.cpp`, a generated file tracked in the upstream
repository; the resulting change can be ignored.

---

## Repository structure

```
.
├── README.md               this file
├── UPSTREAM_README.md      README of the BP-SF repository
├── lab.py, mw_exact.py     test harness around the reference BP-SF decoder
├── rescue/
│   ├── README.md           commands for every experiment
│   ├── finish/             Rescue A        (verify/: independent implementation)
│   ├── votesolve/          Rescue B        (verify/: independent implementation)
│   ├── dmem/               BP engine, Relay-BP, BP-SF with DMem-BP trials, Tables 1, 2 and 4
│   ├── reference/          baselines: BP-OSD, additional trials, exact minimum-weight decoding
│   └── scouts/             preliminary experiments
└── all other files         BP-SF reference code (Dies-Irae/BP-SF, commit 0417d33), unmodified
```

<details>
<summary><b>Log files behind each table</b></summary>

| Result | Log files |
|---|---|
| Tables 1 and 4 | `rescue/dmem/out/compare_288_p0.004_f12.log`, `…_f12_orig.log`, `…_f13_all.log` |
| Table 2 | `rescue/dmem/out/compare_144_p0.003_s1.log`, `…_s1_orig.log`, `…_s2.log` |
| Relay-BP rows | `rescue/dmem/out/official_stats_*.log` |
| Table 3 | `rescue/votesolve/votesolve_*_s1.log` |
| Relay-BP validation | `rescue/dmem/out/official_exact_144.log`, `official_exact_288.log` |
| Port and engine validation | `rescue/dmem/out/check_serial_288.log`, `check_engine_144.log` |
| Independent implementations | `rescue/finish/verify/out/`, `rescue/votesolve/verify/out/` |

</details>

---

## References

1. M. Wang, A. Li, F. Mueller, *Fully Parallelized BP Decoding for Quantum LDPC Codes Can
   Outperform BP-OSD*, HPCA 2026. Code: [Dies-Irae/BP-SF](https://github.com/Dies-Irae/BP-SF).
2. M. Wang, Y. Zhao, A. Li, F. Mueller, *GPU-Based Parallel BP Decoding for Quantum LDPC
   Memory*, arXiv:2610.13879.
3. T. Müller et al., *Improved belief propagation is sufficient for real-time decoding of
   quantum memory*, arXiv:2506.01779. Code: [trmue/relay](https://github.com/trmue/relay)
   (`relay-bp`, Apache 2.0; installed from PyPI, not redistributed here).

Software: [Stim](https://github.com/quantumlib/Stim),
[ldpc](https://github.com/quantumgizmos/ldpc).

## Licence

The BP-SF reference code is released under the MIT licence (see [`LICENSE`](LICENSE),
© 2026 Sanae Kochiya (Ming Wang)). The files added in this repository are released under the
same licence.
