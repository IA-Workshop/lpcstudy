# How to reproduce the results

<!-- techlint: ste flavored -->
<!-- techlint: allow DEV CONF REPRODUCE CONF-1 PASS FAIL NVIDIA RTX -->

This page tells you what you can check yourself, how long it takes, and what result to expect. The levels start with a check of a few seconds and end with a full repeat of the study. The [Glossary of terms](#glossary-of-terms) is at the end.

The repository has two confirmed results. *CONF-1* is the test of the hypotheses of the study design. *Phase J* is the later study of which conditions carry information. The [results guide](docs/results_guide.md) explains both.

## What you can and cannot repeat

| Level | What it shows | Time | What you need |
|---|---|---|---|
| [1. Check the stored results](#level-1-check-the-stored-results) | The reported verdicts follow from the stored records | seconds | A CPU |
| [2. Check that the code runs](#level-2-check-that-the-code-runs) | The whole program works on your computer | about 1 min | A CPU |
| [3. Repeat CONF-1 on a new seed](#level-3-repeat-conf-1-on-a-new-seed) | The findings do or do not hold on new data | 4 to 5 h, or about 45 min on a GPU | 8 CPU threads and 5 GB of memory, or an RTX 4090 |
| [4. Repeat phase J on new seeds](#level-4-repeat-phase-j-on-new-seeds) | The same, for phase J | about 1 h for each seed | A GPU, and 4 CPU threads |

**An exact repeat needs the sealed seeds, and they are not in this repository.** A *random seed* is the number that starts the random-number generator, so it fixes all data of a run. A *sealed seed* is a random seed that the owner drew after the design was frozen. Thus nobody could adjust the design to the data. Only a cryptographic hash of each sealed seed is public. The owner repeated both results with the sealed seeds on the same computer ([What the owner checked](#what-the-owner-checked)). No other person has repeated them yet.

## Before you start

The study was made on Linux with Python 3.13. Other operating systems are not tested.

```bash
git clone https://github.com/IA-Workshop/lpcstudy.git
cd lpcstudy
uv venv --python 3.13          # or: python3.13 -m venv .venv
source .venv/bin/activate
uv pip install -e .            # or: pip install -e .
```

The file `requirements.txt` fixes the versions of the packages, and the install command reads it. For an NVIDIA GPU, also run `uv pip install "jax[cuda12]==0.11.2"`. The file `requirements.lock` lists every package of the computer that made the results, for information.

Each result has a *tag*, which is a permanent name for one version of the code:

| Result | Tag of the frozen code | Tag with the stored result |
|---|---|---|
| CONF-1 | `freeze-1` | `v3-conf1-promoted` |
| Phase J | `freeze-j` | `phase-j-promoted` |
| RQ5, development work only | `rq5-freeze-2` | `rq5-central-fair-dev` |

The current code on `main` is newer than these tags. For levels 3 and 4, use the tag.

## Level 1: check the stored results

```bash
tools/check_results.sh
```

The script makes four checks and prints PASS or FAIL for each one:

1. The files in `promoted/` still have the hashes that were recorded for them.
2. The *ledger*, the record of all decisions, has no changed entry. Each entry contains the hash of the entry before it, so a later change is visible.
3. The frozen code of CONF-1 writes the same report from the stored numbers of that run.
4. The frozen code of phase J gives the same table of verdicts from the stored records of the five seeds.

This level does not repeat a simulation. For CONF-1, it uses the stored verdict of each system. For phase J, it applies the rule of the plan to the stored readings of each seed.

## Level 2: check that the code runs

```bash
python examples/first_forecast.py                       # the method on one system
python -m lpcstudy --preset smoke --out results         # the whole study, very small
```

The second command must end without an error. It writes `results/smoke/RESULTS.md`, `results.json`, `run.log` and a folder of figures. The sample is much too small for a conclusion. Do not read its verdicts as results.

## Level 3: repeat CONF-1 on a new seed

1. Get the frozen code in a separate folder:

   ```bash
   git worktree add --detach ../lpcstudy-freeze-1 freeze-1
   cd ../lpcstudy-freeze-1
   export PYTHONPATH=.       # use the code of this folder, not the installed code
   ```

2. Set the device and the number of threads of the official run:

   ```bash
   export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
   export LPC_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
   ```

   For a GPU, use `JAX_PLATFORMS=cuda`.

3. Start the study on a *development seed*, a public random seed for exploration:

   ```bash
   python -m lpcstudy --preset full --seed-id DEV-1 --out results/replication
   ```

4. Read `results/replication/full/RESULTS.md`. Compare its verdicts with those in `promoted/CONF-1/RESULTS.md`.

To try a shorter run first, use `--preset pilot`. It takes about 1.5 hours and gives wider intervals.

**What to expect.** You get new data, so you get new numbers. Some verdicts can differ, most of all those near the edge of a pass band. The development seeds were used while the study was designed. Thus a run on one of them is a useful check, but it is not an independent test. For new data, add your own entry to `seeds/development_seeds.json` before you look at any result.

The [CONF-1 procedure](docs/study/procedure_conf1.md) describes every step of the program, so that you can also write it again from the start.

## Level 4: repeat phase J on new seeds

1. Get the frozen code, as in level 3, with the tag `freeze-j` and the folder `../lpcstudy-freeze-j`.
2. Run the simulation for a seed. The first command uses the same time unit as the official runs:

   ```bash
   mkdir -p results/j-DEV-5/phasej/cache
   cp docs/study/preregistration_phase_j/lyapunov.json results/j-DEV-5/phasej/cache/
   JAX_PLATFORMS=cuda python -m lpcstudy --preset phasej --seed-id DEV-5 \
       --skip-robustness --states-dump --out results/j-DEV-5
   ```

3. Analyze the run on the CPU:

   ```bash
   export JAX_PLATFORMS=cpu
   python tools/lpc_contrib.py results/j-DEV-5/phasej --replication --jobs 4 \
       --out results/j-DEV-5/contrib-j
   python tools/lpc_contrib_ce.py results/j-DEV-5/phasej --replication --jobs 4 \
       --abd results/j-DEV-5/contrib-j/contrib.json --out results/j-DEV-5/contrib-j
   ```

4. Compare the readings in `contrib.md` and `ce.md` with those of a stored seed, for example `promoted/phase-J/CONF-5/`.

The [phase J plan](docs/study/preregistration_phase_j.md) gives the claims and the rule that combines five seeds. The state files of a run need about 720 MB.

## How equal two runs are

| What is the same | What to expect |
|---|---|
| Seed, code, computer and number of threads, on a CPU | Each number is equal, bit for bit |
| Seed and code, on a GPU | Small differences between two runs are possible |
| Seed and code, on another computer, device or number of threads | Statistical agreement, not equal numbers. A verdict near the edge of a band can change |
| Code only, with another seed | New data and new numbers |

The cause is the order of floating-point sums, which depends on the hardware. In a chaotic system, a difference in the last digit grows until the two orbits are different. To compare two runs, use:

```bash
python3 tools/compare_runs.py RUN_A/full/results.json RUN_B/full/results.json
```

## What the owner checked

**CONF-1**

- The official run used a CPU with 8 threads and took 4.3 hours. A second run of the same code on the same computer gave equal values for all 20,766 stored numbers.
- A run on a GPU agreed statistically on all 18 parts of the primary hypotheses. The largest difference was 2.21 standard errors, and the limit was 3.4. Because the orbits differ, 11 stored verdict words differed. The words of the CPU run are the official ones. The [CONF-1 report](promoted/CONF-1/report.md) lists the differences in section 8.
- Each number in the findings document has a trace to one stored value in `results.json`. The document is `docs/archive/notes/2026-10-20-prelim-findings-conf1.md`, with its `.trace.csv` and `.sources.json`. It keeps its name from before the promotion, and `promoted/CONF-1/report.md` is the promoted copy. The check of the trace is `python3 tools/findings_build.py check docs/archive/notes --stem 2026-10-20-prelim-findings-conf1 --td "$PWD/docs/archive/notes/2026-10-20-prelim-findings-conf1.compare.txt"`. The tool is not on `main` anymore, so check out commit `3c0079f` first. The check works only in the folder where the document was made, because the document records absolute paths.
- Two audits: `docs/archive/notes/2026-10-21-audit-pre-promotion-conf1.md` and `docs/archive/notes/2026-10-22-audit-promotion-conf1.md`.

**Phase J**

- The validation checks passed for all three systems on all five official runs, so no row is missing.
- The owner ran each seed a second time with the same frozen code. The second runs gave the same reading on every seed for all 48 rows of the claims (section 3 of `promoted/phase-J/report.md`).
- One audit found no blocker: `docs/archive/records/audits/2026-10-28-phase-j-confirmatory.md`.
- The figures and the results guide check each plotted or quoted reading again against `promoted/phase-J/confirm/confirm.json`. The command is `python tools/phasej_figures.py promoted/phase-J --out <dir>`. The tool is in tag `phase-j-promoted`.

**Limits of these checks.** The same person repeated the runs on the same computer. This shows that the program gives the same answer again. It is not an independent repeat.

The records of all runs are in `docs/agent/records/results-manifest.md`. The ledger is `docs/agent/governance/ledger.jsonl`, and `python3 tools/ledger.py verify` checks it.

## Glossary of terms

| Term | Definition | First use |
|---|---|---|
| CONF-1 | The sealed seed of the first confirmed result, and the name of that result. | [Introduction](#how-to-reproduce-the-results) |
| CPU | Central processing unit, the main processor of a computer. | [What you can and cannot repeat](#what-you-can-and-cannot-repeat) |
| development seed | A public random seed (DEV-n) for exploration. A result on it is never a hypothesis test. | [Level 3](#level-3-repeat-conf-1-on-a-new-seed) |
| GPU | Graphics processing unit, a processor for many equal calculations at the same time. | [What you can and cannot repeat](#what-you-can-and-cannot-repeat) |
| ledger | The record of all decisions of the study. Each entry contains the hash of the entry before it. | [Level 1](#level-1-check-the-stored-results) |
| phase J | The second confirmed result: which conditions carry information. | [Introduction](#how-to-reproduce-the-results) |
| promoted | Recorded by the owner in the ledger as an official result of the study. | [What the owner checked](#what-the-owner-checked) |
| random seed | The number that starts the random-number generator of a run. | [What you can and cannot repeat](#what-you-can-and-cannot-repeat) |
| RQ5 | A later set of experiments on development seeds, also called Central Fair. | [Before you start](#before-you-start) |
| sealed seed | A random seed that the owner drew after the design was frozen. Only its hash is public. | [What you can and cannot repeat](#what-you-can-and-cannot-repeat) |
| tag | A permanent name for one version of the code in git. | [Before you start](#before-you-start) |
