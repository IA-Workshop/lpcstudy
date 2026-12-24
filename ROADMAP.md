# Roadmap

This page holds the current status and the open decisions of the study. It is the only status page: update it in the same change as the work.

The full plan up to 2026-12-22 (phases A to J, with task tables, registers and glossaries) is in [docs/archive/workflow/ROADMAP-2026-12-22.md](docs/archive/workflow/ROADMAP-2026-12-22.md). Identifiers such as `WU-0002.15` or `DEC-0039` in the code and the notes refer to that file.

## Done

| Work | Result |
|---|---|
| First confirmatory study (phases A to G) | CONF-1, promoted 2026-10-23 (`promoted/CONF-1/`, ledger entry 40) |
| Phase H: extension systems | Development runs, exploratory |
| Phase J: which conditions carry information | CONF-5 to CONF-9, promoted 2026-10-28 (`promoted/phase-J/`, ledger entry 69) |
| RQ5 Central Fair campaign | Development readings, `docs/agent/notes/rq5/report.md`; reproduced from tag `rq5-freeze-2` |
| Split of `pipeline.py` and `analysis.py` into smaller modules | Pull requests 2 and 7 to 9; stored numbers unchanged |
| Fixes M1 to M4 (code against Methods v2) | Pull request 10; amendment rows 26 to 34 |
| Long-window method, separate from the study method: long fit, misfit test, parameter correction | Development comparison, exploratory: C1 and C2 pass, C3 fails in 1 of 9 cells ([note](docs/agent/notes/2026-12-24-long-window-method.md)) |
| Trust horizon of the long-window method: how far ahead the corrected equations hold, and what ends the forecast | Development comparison, exploratory: version 2 fails E3 and E4, version 2.1 passes E1 to E5 on new seeds ([note](docs/agent/notes/2026-12-24-trust-horizon.md)) |

## Next

The owner adopted this order on 2026-12-24. The theme is geometry-based local predictability: insight and grounded interpretation come before accuracy.

| Step | Work | Done when |
|---|---|---|
| 1 | Fast, repeatable screening on the GPU: `tools/screen.py`, then NGRC on JAX | `tools/screen.py --device gpu --repeat 5` reports 0 different values on the owner's PC (done 2026-12-24: 0 of 107,769). `tools/ngrc.py --device gpu --check --repeat 2` passes there |
| 2 | Screen the conditions: alignment (does the error point where it grows?), gain at the horizon, curvature. Core systems first, then the extension systems | The fixed rules in `lpcstudy/screening.py` are read on each system (done 2026-12-24: 9 systems, DEV-0 to DEV-2, at 1 Lyapunov time; gain at the horizon passes 24 of 27, alignment 22, curvature 8) |
| 3 | Separate errors of the start state from errors of the model, also when an equation term is missing | The screen names the cause, or answers "cannot tell" (2026-12-24, first answer: `lpcstudy/error_budget.py` predicts both parts for each state when the equations are 1% wrong, but fails its rules at 5%. Pull request 13 has the test that names the cause) |
| 4 | New method version, frozen and confirmed on new sealed seeds | The owner promotes the result |
| 5 | Show the method on a chaotic circuit | |

A screen is exploratory. It uses development seeds, may use single precision, and its numbers are never study results. Study runs stay in float64.

## Open decisions (owner)

| Decision | Options |
|---|---|
| Phase I, the confirmatory study of the extension systems (paused) | Resume stages P3 to P6, or retire it |
| T5c library-direction result of RQ5 | Plan a pre-registered confirmatory round on new sealed seeds, or none |
| WU-0019, close-out of the first study | Retention of the records and a review of the governance |
