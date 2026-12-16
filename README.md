# Kaggle VQCC: frontier tracking and analysis tools

Working notes and tools for the Kaggle competition
[Google Quantum AI – Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation).

The competition asks for the cheapest verified circuits for three subroutines of fault-tolerant quantum algorithms.
The score is the geometric mean, over the three tasks, of reference cost divided by submitted cost.

| Task | What it computes | Cost |
|---|---|---|
| `invsqrt` | phase proportional to 1/√x for a 22-bit x | qubits × (Toffolis + T/4) |
| `dqi` | Reed–Solomon syndrome decoder for decoded quantum interferometry | repetition factor × qubits² × Toffolis |
| `dfthcsos` | block encoding of a FeMoCo Hamiltonian | λ_eff × Toffolis × qubits |

## What this repository is

It is **not** an original solution. As of 15 December 2026 the submission is a verified *public* portfolio
(score 33.63887, rank 533 of 4,944; it was 33.63509 on 14 December), assembled from circuits other participants published under Apache-2.0.
What is here is the tooling around that:

- a tracker that follows the public frontier, verifies every new file with the official verifiers, and submits only
  a strictly cheaper verified portfolio;
- analysis scripts that tested whether the public designs can still be improved. Every one of those tests came back
  negative; the results are listed below because they may save someone else the time.

No competition data, circuits or tables are included. Download them from Kaggle.

## Layout

| Path | Contents |
|---|---|
| `tools/track_frontier.py` | Frontier tracker: lists top public notebooks, downloads outputs, verifies unseen files, builds and optionally submits the cheapest verified portfolio |
| `tools/track_daily.sh` | Cron wrapper for the tracker (locks, logs, stops after the deadline) |
| `inv/extract.py` | Tags each rotation of an `invsqrt` circuit and recovers, for all 3,133,452 inputs, which rotations fire |
| `inv/lp.py` | Linear program for the rotation angles that maximise the smallest error margin |
| `inv/lp_drop.py` | Tests whether any single rotation can be removed after re-tuning the others |
| `chem/precompute.py`, `chem/model.py` | Differentiable model of the chemistry cost and its accuracy gates (matches the official verifier to about 10 digits) |
| `chem/feas.py`, `chem/cont.py`, `chem/sens.py`, `chem/sens2.py` | Feasibility and sensitivity experiments on the chemistry factorization |
| `chem/refit.py`, `chem/refit2.py` | Early constrained refits (stalled; kept for reference) |
| `chem/refit/run.py` | Driver for the refit cell published in goodpjw2008's notebook (the cell itself is not included) |

## Findings

All figures were measured locally with the official verifiers on the public circuits of 14 December 2026.

**`invsqrt` (public best about 60,112; 36 qubits, about 1,433 Toffolis, 33 rotations)**

- All 14 workspace qubits are live in 35 of 40 equal time slices, so there is no brief peak to shave for a 35-qubit version.
- The 33 rotation angles are exactly optimal: re-solving for them gives the same margin (3.19 × 10⁻¹² turns).
- None of the six smallest rotations can be dropped; each removal leaves a negative margin after re-tuning the rest.

**`dfthcsos` (public best about 244,110,468; shape (R, B, C) = (9, 127, 45), 7-bit angles)**

- At the public angle words, 45 columns are the minimum: the smallest reachable error is 0.0196 at C = 45 and 0.0206 at C = 44, against a limit of 0.02.
- Smaller shapes that the cost formulas favour, such as (9, 63, 45) or (18, 63, 22), miss the error limit by a wide margin even with continuous vectors.
- Relaxing the error limit from 0.020 to 0.025 barely changes λ_eff, so the accuracy gate is not what holds the cost up.
- Seven runs of the published refit from the two newest public tables found no improvement.

**`dqi` (public best about 3.05 × 10¹¹, 900 qubits)**

- Not attacked. Verifying one circuit needs about 9.3 GB of RAM.
- The frontier file passed with zero failed shots on the public board but showed 2 failed shots in one local run, so it carries some risk on the final secret-salt run.

## Setup

- Python **3.13** is required: the prebuilt `kickmix.so` from the competition data does not load on 3.11 or 3.12.
- Packages: `kaggle`, `six`, `numpy`, `scipy`, `torch` (CPU build is enough).
- A Kaggle API token in `~/.kaggle/`, and the competition rules accepted on the website.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python kaggle six numpy scipy torch
.venv/bin/kaggle competitions download google-verifiable-quantum-circuit-compilation -p data
unzip -q data/google-verifiable-quantum-circuit-compilation.zip -d data/comp

# dry run of the tracker; add --submit to submit a strictly cheaper verified portfolio
.venv/bin/python tools/track_frontier.py --top 10 --skip-dqi
```

The scripts use absolute paths under `/home/maik/QuantumAI`; change them to your checkout before running.

## Credits

The submitted circuits and tables are the work of their authors, published on Kaggle under Apache-2.0.
**Syed Asad Ali** is the original builder of the inverse-square-root generator, the DQI decoder generator and the
chemistry loader compiler that the public circuits descend from. Later public contributions used here come from,
among others, Kaliden Aiarys, goodpjw2008, kozykappa, Vladislav Lavrentev (lightningv08), Areeb Ali, Ertuğrul Özer,
Aaron Flouro's team and Alex Chilton; each notebook carries its own full credit chain.

The verifiers and the kickmix engine are from Google Quantum AI (Qualtran).
