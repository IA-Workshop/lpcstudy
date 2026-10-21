# lpcstudy — v1 research code

> **Development bundle (2026-10-10).** This is the v1 code as run for the pilot, plus governance (`docs/agent/governance/`), work records (`docs/agent/records/`), seeds (`seeds/`) and study documents (`docs/study/`). Start with `.claude/CLAUDE.md` (Claude Code reads it automatically). The study design is now v3. The hypothesis identifiers are the v3 ones (WU-0002.2).


This is the working prototype for the pilot study **"State-dependent allocation between an analog (CP) and a physics-based (PLP) forecaster via local predictability conditions"**.

It runs proposal stages (i)–(v) end to end:

- (i) system generation;
- (ii) mechanism validation;
- (iii) allocation and horizon testing;
- (iv) state abstraction and benchmarking;
- (v) robustness.

It then evaluates every pre-registered hypothesis (v3 ids H1a–H3c, Q-N) and writes a results report.

The Methods document (`methods_experimental_procedures_v1.md`) is the specification. Every constant lives in `lpcstudy/config.py`.

## Install and run

```bash
pip install -r requirements.txt                    # pinned (LPC.PC.17)
pytest -q tests                                   # unit tests (about 5 s)
python -m lpcstudy --preset smoke --out results   # end-to-end plumbing check (about 1 min)
python -m lpcstudy --preset pilot --out results   # pilot sample sizes (about 70 min, 2 CPU cores)
python -m lpcstudy --preset full  --out results   # study sample sizes (hours on CPU; use a GPU)
python -m lpcstudy --preset pilot --out results --report-only   # rebuild report from results.json
```

Useful options:

- `--systems lorenz63 rossler` restricts the core systems.
- `--skip-robustness` skips stage (v).

On a CUDA machine, `pip install "jax[cuda12]"`; the code runs unchanged. All computations use float64.

## Layout

| Module | Contents |
|---|---|
| `config.py` | `StudyConfig`; presets `full`, `pilot`, `smoke` |
| `systems.py` | Lorenz-63, Rössler, Chua; RK4 flow maps; Benettin λ_max |
| `embedding.py` | delay vectors; AMI delay selection; autocorrelation time |
| `data.py` | trajectories, normalization, whitening, library/construction/calibration/test splits |
| `networks.py` | MLP training (learned initial guess of ψ; error-predictor allocator) |
| `estimation.py` | ψ = learned initial guess + Levenberg–Marquardt refinement with the model |
| `dynamics.py` | batched forecasts; amplifier g_H; growth exponents; observability ν (forward formula) |
| `ensemble.py` | CP library; per-draw forecasts; oracle moments; evaluation draws with deployable features |
| `oracle.py` | oracle state quantities; w*, curvature; characteristic and realized horizons |
| `allocation.py` | rules A0–A5, A4o, A*; seed proxies; regime trees |
| `pipeline.py` | `Study` (caches, cells), rule fitting, scoring |
| `analysis.py` | statistics behind every hypothesis |
| `experiments.py` | stage orchestration; robustness |
| `validation.py` | validation gate V1–V6 |
| `statistics.py` | Kaplan–Meier, log-rank, Holm, block bootstrap, partial correlation |
| `report.py` | verdicts, `RESULTS.md`, figures |

## Outputs

`results/<preset>/` contains:

- `results.json`: all numbers.
- `RESULTS.md`: hypothesis table, rule scores, validation and robustness tables.
- `figures/*.png`
- `run.log`

## Conventions

- Time is measured in observation steps; 1 Lyapunov time = 30 steps for every system.
- Observations are in units of σ_x; latent quantities are in whitened coordinates. Seeds, ν, g_H and the profile are therefore dimensionless.
- The weight w is always the weight on CP.
- Errors are measured against the noise-free truth. Realized horizons use the noisy verifying observation.

## Entering a ledger entry (owner)

One command, from any directory, in the **develop worktree**:

```bash
tools/enter.sh <type> "<one-line text>" [--decision DEC-nnnn] [--quote "your exact words"] [--date YYYY-MM-DD]
```

It checks that it runs on branch `develop`, runs `ledger.py verify`, appends the entry (you as actor, role human owner, authority PRIME.1 plus the decision), runs `verify` again, and commits the ledger file only as `Ledger: <type> <text>`. Add `--dry-run` first to see the exact command without writing anything.

Examples:

```bash
# ruling
tools/enter.sh ruling "S6 is in scope; concurrent runs allowed" --decision DEC-0039 --quote "S6 i sin scope. concurrent runs are allowed."
# authorization (say what is authorized and its limits)
tools/enter.sh authorization "CPU run of CONF-1, full preset" --authority "LPC.AUTH.6; DEC-0031" --quote "go" --data '{"run": "runs/confirmatory/run-1"}'
# waiver made after the fact: --retroactive needs the date of the act
tools/enter.sh waiver "Run started before the entry was made" --retroactive --date 2026-10-19 --quote "entered retroactively"
# amendment of a governed file (its hash is recorded)
tools/enter.sh amendment "ROADMAP.md amended: phase H" --decision DEC-0037 --files ROADMAP.md
```

Rules:

- Append only in the develop worktree, never in `main` and never on a work-unit branch (the tool refuses). `main` gets the ledger only by copying it when needed, in the main worktree: `git checkout develop -- docs/agent/governance/ledger.jsonl` (add each governed file the entry hashed, for example `ROADMAP.md` after an amendment, and nothing else), then commit. The tool prints the exact command at the end and never touches `main`.
- Entries are never edited or removed. A mistake is corrected by a later entry.
- If `verify` fails (before or after), the tool stops and says so. Do not edit the ledger or retry. Run `python3 tools/ledger.py verify` for the message, and give it to the agent.
- Records (`docs/agent/records/decisions.md`) are written by the agent from your words; the tool only reminds you.
- Run it in a terminal. Without a terminal (a script or an agent) the tool demands `--actor` and `--role` explicitly, and a ruling, authorization, waiver, promotion or commitment demands `--quote`; nothing is attributed to you by default. `--data` may not set `quote`, `source`, `ruled_on`, `act_date`, `entered_on` or `entered_after_run` (use the options).
- If the commit fails after the entry was appended, the tool says so; commit the ledger file yourself and do not run it again.
- Owner action (settings): add the tool to the `ask` list of `.claude/settings.json`, so an agent cannot run it without your approval, as for `ledger.py append`. Lines to add: `"Bash(tools/enter.sh *)"`, `"Bash(bash tools/enter.sh *)"`, `"Bash(python3 tools/enter.py *)"`, `"Bash(python tools/enter.py *)"` (and the absolute-path forms you use).
