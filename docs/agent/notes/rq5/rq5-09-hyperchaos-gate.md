# RQ5-09: rossler_hyper gate at D = 7 and D = 10

Branch `rq5-09` (from `wu/rq5-central-fair`). Development seeds DEV-1, DEV-3, DEV-4 only. GPU, lock `/tmp/lpcstudy-gpu-2.lock`, one run at a time, commit `0d676d5`, clean tree.
D = 7: preset `full --systems rossler_hyper`. D = 10: new preset `rq5hd` (`full` with `embedding_dim` 10, `core_systems` rossler_hyper, no robustness systems).

## Gate (V1, V2, V4, V5, V6, V7 from `validation.gate_status`)

| D | Seed | V1 | V2 | V4 | V5 | V6 | V7 | Gate | CRLB ratio (0.8 to 1.2) | KM dev (< 0.01) | RK4 dev (< 1e-3) | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | DEV-1 | pass | pass | pass | pass | pass | pass | **pass** | 1.0003 | 0.00583 | 1.7e-7 | 3797 |
| 7 | DEV-3 | pass | pass | pass | pass | pass | pass | **pass** | 1.0212 | 0.00583 | 4.5e-7 | 2900 |
| 7 | DEV-4 | pass | pass | pass | pass | pass | pass | **pass** | 0.9948 | 0.00583 | 4.0e-7 | 2847 |
| 10 | DEV-1 | pass | pass | pass | pass | pass | pass | **pass** | 0.9995 | 0.00583 | 1.0e-7 | 2729 |
| 10 | DEV-3 | pass | pass | pass | pass | pass | pass | **pass** | 1.0026 | 0.00583 | 1.9e-7 | 2812 |
| 10 | DEV-4 | pass | pass | pass | pass | pass | pass | **pass** | 1.0827 | 0.00583 | 3.0e-7 | 2782 |

No orbit refusal in any run (all exit 0). No redraw. The KM deviation is the same in every run (it comes from the system, not the seed).

## Choice of D (T5cf section 5.1 rule)

Primary D = the smallest D in {7, 10} that passes V1 to V7 on all three seeds. D = 7 passes on all three. **Chosen D = 7**; D = 10 is the sensitivity row (it also passes on all three).

## Reported items for T5f

| Item | Value |
| --- | --- |
| AMI delay (`ami_delay`) | 6 (all seeds, both D). The gate used `delay` 5 at D = 7 and 3 at D = 10 (as `build_context` sets it per D). |
| lambda_max (cache of the GPU runs, 2e6 steps, interval 0.1) | 0.112729 |
| Orbit max abs (same run) | 149.6 (bound 460) |

## Lyapunov spectrum and D_KY (code, `lyapunov_spectrum`, `kaplan_yorke`)

`tools/rq5_hd_spectrum.py`: Benettin with QR, RK4 at max_dt 0.005, interval 0.1, burn-in 5000, 2e6 steps, CPU, start state of the spec.

| Quantity | Code | Unconfirmed secondary value (ngrc-spec addendum) |
| --- | --- | --- |
| lambda_1 | 0.112205 | 0.112 |
| lambda_2 | 0.021676 | 0.019 |
| lambda_3 | -1.3e-5 | 0 |
| lambda_4 | -25.0445 | -25.188 |
| Sum | -24.9106 | |
| D_KY | 3.0053 | about 3.005 (the note's own arithmetic) |

- No published value is confirmed (addendum). The comparison is to unconfirmed numbers and is not a validation.
- Same algorithm on GPU gave lambda_1 = 0.112729 (cache above), a difference of 0.47%. That is the sampling and round-off spread of a 2e6-step finite-time estimate on a chaotic orbit; do not quote lambda_1 beyond two digits.
- The time unit comes from the cached GPU value. One Lyapunov time is about 8.9 time units.
- The second positive exponent (0.022, 19% of lambda_1) is not part of the time unit.
- Takens: D_KY about 3.005 gives 2 D_box + 1 near 7; the bound of the addendum would give 8. D = 7 passes the gate in practice; this is not a guarantee.

## Additive proof

Smoke preset, DEV-1, CPU, `wu/rq5-central-fair` (git archive) against `rq5-09`: `tools/leafdiff.py` on the two `results.json`: leaves 5664 / 5664, different 0, removed 0, added 0. The new code is a preset entry and two new functions in `systems.py`; no existing function changed.

## Code and tests

- `lpcstudy/config.py`: `RQ5HD`, `PRESETS["rq5hd"]`.
- `lpcstudy/systems.py`: `lyapunov_spectrum` (same guard as `lyapunov_guarded`: |x| of the first coordinate, raises `OrbitDivergence`), `kaplan_yorke`.
- Tests: `test_config.py` (rq5hd differs from full in four fields; preset set), `test___main__.py` (`--preset rq5hd` config), `test_extension_systems.py` (spectrum of a linear system equals its rates, atol 1e-7; Lorenz-63 sum equals minus the trace, tol 1e-3; divergence refused; D_KY by hand arithmetic).
- Blast radius run once: `test_config.py`, `test___main__.py`, `test_extension_systems.py`: 142 passed, 1 failed (guard measured max over all coordinates; Lorenz-63 bound is on |x|); fixed, `--lf` on that test: 1 passed.

## Deviations

A CPU smoke run overlapped the start of the first GPU run (different devices; no GPU run overlapped another).
