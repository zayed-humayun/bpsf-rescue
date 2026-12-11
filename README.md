# Rescuing BP-SF's failed retries

An add-on for **BP-SF**, the parallel belief-propagation decoder for quantum LDPC codes by
Ming Wang, Ang Li and Frank Mueller (HPCA 2026).

When none of BP-SF's 100 parallel retries converges, BP-SF has no answer and all the work is
thrown away. This project reuses that thrown-away work to still produce an answer.

This repository is the authors' code ([Dies-Irae/BP-SF](https://github.com/Dies-Irae/BP-SF),
commit `0417d33`, not modified) plus:

- `rescue/` — the two rescue methods, the baselines, the comparison with Relay-BP, all result logs
- `lab.py`, `mw_exact.py` — a small test bench around the authors' decoder

The authors' original readme is in [`UPSTREAM_README.md`](UPSTREAM_README.md).

## The idea

BP-SF decodes one shot like this:

1. Run BP once. If it converges, done.
2. If not, pick the faults that kept oscillating, flip small sets of them, and run BP again:
   100 retries, in parallel.
3. Return the first retry that converges. **If none converges, there is no answer.**

On the larger codes, almost all of BP-SF's failures are these "no answer" shots
(134 of 156 failures on the 108-qubit code, 40 of 47 on the 144-qubit code, all of them on the
288-qubit code). But each failed run still ends with a guess that is nearly right. Two ways to
use those guesses:

**Rescue A — finish.** Keep a failed guess. It explains almost all of the syndrome. Run plain
BP on the small part that is left over (up to 3 rounds). Do this for every failed guess and
keep the cheapest finished answer. This uses BP only.

**Rescue B — vote solve.** Let all failed guesses vote on which faults happened. Order the
faults by votes, solve the check equations in that order (the linear algebra of OSD-0), then
try every single switch and keep the cheapest answer. This needs a matrix solve.

Only the no-answer shots are touched. Every other shot is decoded exactly as before.

## Results

Numbers are **failed shots** (logical errors). Lower is better. All runs are memory
experiments on bivariate bicycle codes with circuit-level noise, sampled with Stim, set up as
in the authors' scripts.

### 288-qubit code `[[288,12,18]]`, noise p = 0.004, 8,000 shots

| Decoder | Failures | with rescue A | with rescue B |
|---|---:|---:|---:|
| Original BP-SF | 41 | 5 | **1** |
| Newer BP-SF (memory-BP retries) | 177 | 26 | **1** |
| Relay-BP, first answer | 1–2 | | |
| Relay-BP, cheapest of 5 answers | 0 | | |

Controls on the same shots (original / newer BP-SF):

| Instead of a rescue… | Failures |
|---|---:|
| …run 300 / 500 more retries | 19 / 45 |
| …the same solve without the votes (ordered by one BP run's beliefs) | 8 / 22 |
| …the vote solve without the single switches | 10 / 10 |

### 144-qubit code `[[144,12,12]]`, noise p = 0.003, 20,000 shots

| Decoder | Failures | with rescue A | with rescue B |
|---|---:|---:|---:|
| Original BP-SF | 45 | 10 | **8** |
| Newer BP-SF (memory-BP retries) | 18 | 17 | 14 |
| Relay-BP, first answer | 18 | | |
| Relay-BP, cheapest of 5 answers | 11 | | |

A second set of 20,000 shots gave the same picture: newer BP-SF 25 → 20 (A) / 19 (B);
Relay-BP 18–20 (first answer) and 6–13 (cheapest of 5).

### Authors' own decoder, recorded shots, noise p = 0.003

| Code | Shots | BP-SF | with rescue A | with rescue B |
|---|---:|---:|---:|---:|
| `[[72,12,6]]` | 150,000 | 2605 | 2479 | 2445 |
| `[[108,8,10]]` | 40,000 | 156 | 73 | 39 |
| `[[144,12,12]]` | 20,000 | 47 | 12 | 13 |

### What this shows

- The rescues clearly help the original BP-SF, and the gain grows with the code:
  5–6% fewer failures on 72 qubits, 53–75% on 108, about 73% on 144, 88–98% on 288.
- On the 288-qubit code the rescues bring both BP-SF versions level with Relay-BP
  (1 failure against 0–2 in 8,000 shots). That is a tie, not a win.
- On the 144-qubit code Relay-BP's "cheapest of 5" is still ahead. There, part of BP-SF's
  failures are *wrong answers* (BP converged, but to the wrong logical class). The rescues only
  act when there is *no answer*, so they cannot fix those.
- The votes matter: the same solve ordered by a single BP run's beliefs is clearly worse, and
  simply running more retries is worse still.

## Limits

- **Re-implementations.** Relay-BP and the newer BP-SF were re-built from their papers.
  IBM's released Relay-BP code was not used, and the code of the newer BP-SF is not public
  yet. My re-build of the newer BP-SF does *worse* than the original on the 288-qubit code
  (177 against 41), which may be a fault of the re-build.
- **Port of the original.** For the 144 and 288 comparisons the original BP-SF is my own port
  of the authors' decoder into a faster engine. It was checked against their code (same BP
  results on 120 of 120 shots with a fixed schedule; 45 against 47 failures on 144; 2 against 2
  on 288 at p = 0.003), but it is not their code. The last table above uses their code directly.
- **One noise level on 288.** At p = 0.003 failures are too rare to compare (2 in 6,000 shots).
- **Small counts.** Most tables rest on tens of failures.
- **Cost.** Rescue B's solve takes about 2.5 s per no-answer shot on the 288-qubit code
  (plain numpy), the kind of step BP-SF was designed to avoid. Rescue A uses BP only but costs
  about 29,000 extra BP steps per no-answer shot. No-answer shots are 0.2–2% of all shots.
  Nothing was timed on a GPU.
- **Small codes.** A rescued answer can be wrong. On 108 qubits about a quarter of rescue A's
  answers are wrong (30 of 113); on 72 qubits most are (222 of 348), so the gain there is small.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build the two Cython extensions (the authors' BP, and the engine used for the comparison):

```bash
(cd minimal_bp_decoder && PYTHONPATH=./src_python python setup.py build_ext --inplace)
```

```bash
(cd rescue/dmem && python setup.py build_ext --inplace)
```

(The first build rewrites `_bp_decoder.cpp`, a generated file that the authors keep in git.
That change can be ignored.)

Then, from the repository root:

```bash
export PYTHONPATH=$PWD/minimal_bp_decoder/src_python:$PWD/rescue/stubs:$PWD/rescue/dmem
```

Quick test (under a minute): Relay-BP, both BP-SF versions, both rescues and the controls on
400 fresh shots of the 144-qubit code.

```bash
python rescue/dmem/run_compare.py 144 0.003 400 f7 2 400 all
```

All other commands, and a map of the folders, are in [`rescue/README.md`](rescue/README.md).

## Where the numbers come from

| Table | Log files |
|---|---|
| 288-qubit code | `rescue/dmem/out/compare_288_p0.004_f12.log`, `…_f12_orig.log`, `…_f13_all.log` (2,000 + 6,000 shots) |
| 144-qubit code | `rescue/dmem/out/compare_144_p0.003_s1.log`, `…_s1_orig.log`, `…_s2.log` |
| Authors' own decoder | `rescue/votesolve/votesolve_*_s1.log`, re-checked in `rescue/finish/verify/out/` and `rescue/votesolve/verify/out/` |
| Engine checks | `rescue/dmem/out/check_serial_288.log`, `rescue/dmem/check_engine.py` |

## Credits and licence

- **BP-SF**: Ming Wang, Ang Li, Frank Mueller, *Fully Parallelized BP Decoding for Quantum LDPC
  Codes Can Outperform BP-OSD*, HPCA 2026. Code: [Dies-Irae/BP-SF](https://github.com/Dies-Irae/BP-SF).
- **Newer BP-SF**: Ming Wang, Yanbo Zhao, Ang Li, Frank Mueller, *GPU-Based Parallel BP Decoding
  for Quantum LDPC Memory*, arXiv:2610.13879.
- **Relay-BP**: Tristan Müller et al., *Improved belief propagation is sufficient for real-time
  decoding of quantum memory*, arXiv:2506.01779.
- Tools: [Stim](https://github.com/quantumlib/Stim), [ldpc](https://github.com/quantumgizmos/ldpc).

The authors' code is under the MIT licence (see [`LICENSE`](LICENSE), © 2026 Sanae Kochiya
(Ming Wang)). The added files are offered under the same licence.
