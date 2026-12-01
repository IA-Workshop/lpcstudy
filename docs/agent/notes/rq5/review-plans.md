# Review of the RQ5 plans (plan-t5a.md, plan-t5bde.md, plan-t5cf.md)

Reviewer: `reviewer`, claude-opus-5-5, 2026-11-15, branch `wu/rq5-central-fair` at 7868ae9. Inputs: "Central Fair Experiments.pdf" (all 16 pages), ngrc-spec.md, `.claude/CLAUDE.md`, `.claude/rules/`, and the code at HEAD. No test was run because no code changed. The plans were not edited.

**Verdict: changes required.** There are 4 blockers, 12 fixes and 7 notes. Severity: **blocker** means the plan must not run as written. **Fix** means correct it before the work package starts. **Note** is advisory.

## Coverage against the PDF

Every PDF requirement in §§3–10, 12 and 14 is covered or listed as a deviation, with these exceptions:
- the T5b/T5e variations of T5f (R-F5);
- separate oracle storage for T5c (R-F8);
- the per-origin record of the selected actions (R-N6);
- the optional accuracy–utility trade-off in §11 (R-N6).

The deviations are listed and justified (T5a §7, T5bde §8, T5cf §9), including the change from "confirmatory" to held-out development seeds. No plan draws or reads the sealed seed or uses the CONF path. The cited functions exist and behave as stated, apart from the issues below. The window identity `windows[..., W−1−jτ] == inputs[..., j]` matches `embedding.delay_vectors`, whose order is (x_t, x_{t−τ}, …). Also confirmed in the code:
- the nested libraries (`AnalogLibrary.build` takes the first n_lib admissible points);
- the library gap (`theiler + history + H_max`);
- `F2_STARTS`, and the `_fn` init field;
- `make_estimator("classifier")`, and `GRID` with 3 settings;
- `ratio_reading_reason`;
- `admissible_thresholds`;
- `statistics.MIN_STATES` = 50.

## Blockers

**R-B1. T5bde uses DEV-5 to DEV-9, which were consumed by phase J, as its held-out set.** Sections: §2.1 "Seeds", §2.3 step 5, §8 item 1, §9 question 2, WP8.
- Correction: the held-out set is DEV-10 to DEV-14, which are already registered. Training and tuning stay on DEV-1 to DEV-4. Delete the owner question in §9 because it is decided.

**R-B2. T5c estimates on DEV-3 to DEV-7.** Sections: T5cf §3 "Seeds", §9 M9, WP C4, and F3 (rossler_hyper T5c "on DEV-3 to DEV-7").
- DEV-3 and DEV-4 are design seeds, and DEV-5 to DEV-7 are consumed.
- Correction: all T5c and T5f estimates use DEV-10 to DEV-14. DEV-1 to DEV-4 may be used only for development. For example, add a DEV-2 pipeline dry run before the freeze, because C4 currently has none.

**R-B3. There is no common freeze before the shared held-out seeds are read.**
- T5a WP7 runs DEV-10 to DEV-14 under its own `rq5-t5a-freeze`.
- T5bde WP8 has a separate freeze.
- T5c (C4) and T5f (F2–F4) have no freeze at all.
- All tests share DEV-10 to DEV-14. The first held-out run therefore exposes held-out A5 errors, profiles and failure counts while the T5b and T5c criteria are still open (PDF §10, last line).
- T5a P2 (`git diff rq5-t5a-freeze -- lpcstudy/rq5` is empty) also breaks as soon as T5b or T5c code lands in `lpcstudy/rq5`.
- Correction: make one joint `rq5-freeze` commit and tag, before any DEV-10 to DEV-14 run. It covers:
  - `lpcstudy/rq5/**` and `tools/rq5_*`;
  - `t5a-frozen.json`;
  - the T5bde PLP variant, b and the cost constants;
  - the T5c constants;
  - the T5f variation manifest (every held-out cell that will be run).
- Scope P1–P3 to the joint tag, and add P1–P3 to T5cf (C4, F2–F4). Each held-out seed is run once, from that manifest.

**R-B4. The reproduction criteria contradict DEF-0033 and DEF-0035.** Both are accepted by the owner (ledger seq 54 and 68): GPU runs are not bitwise reproducible, and ψ's network weights can differ between runs of the same seed.
- **T5cf §4 A4** asserts that "GPU regeneration has been bitwise on this host" and that on a mismatch "no T5c number is reported". That can block T5c on a known, accepted cause.
- **T5bde §4.7** is bitwise.
- **T5a R3** tolerates 1e-5 on the basis of DEF-0033 (ν̂ only), not DEF-0035 (the weights).
- Correction: use one rule for all three plans, fixed now:
  - The CP side is bitwise and mandatory: `context.main_digest`, `cp_err_full`, `E_C`, `eps_s`, `oracle_state`.
  - The PLP side is bitwise if and only if `estimators/*/weights_digest` equals the reference's. The reference `results.json` stores it.
  - Otherwise use tier T3:
    - report the maximum difference and every differing leaf;
    - apply a statistical criterion fixed before the run, for example per-system A5 test MSE at H_ref and mean `w_star_href` inside the reference's block-bootstrap 95 % interval;
    - do not hold back the test.

## Fixes

**R-F1. Use one baseline per held-out seed.** Sections: T5a §2.1 `baseline.py`, T5bde `tools/rq5_interventions.py`, T5cf C2 driver.
- Each plan builds its own `Study`. Separate processes retrain ψ, which may train to different weights (DEF-0035). The "same baseline hybrid" would then differ between T5a, T5b/d/e and T5c on the same seed. T5d-B (which uses the T5b responses) and the T5f comparisons depend on that baseline.
- The work is also duplicated. All 6 T5c baseline core cells are among T5a's 8 S3/S4 cells, and the T5bde core cell is T5a's core cell.
- Correction: run one RQ5 GPU driver per seed (one `Study`). It writes the core cells, the evaluation draws and the ψ digests to `rq5/store`. T5b, T5d, T5e and T5c read them, and they assert `weights_digest` equality.

**R-F2. The plans use different presets.**
- T5a and T5c use `full` (n_test 1000). T5bde uses `phasej` (n_test 4000).
- `PHASEJ` changes only n_test, and its first 1000 test states coincide with `full` (config.py docstring).
- Correction: run the held-out seeds once at `phasej`. Fix now that T5a's primary uses the first 1000 test states (as written: 5 × 1000 × 4) and T5c's test split is the same 1000 states.

**R-F3. T5bde does not adopt the shared origins interface.** Sections: T5bde §2.2 `noisy_history` and the module layout.
- `noisy_history` uses the stream "rq5-history" with lengths up to 2(D−1)τ+1. T5a `rq5/origins.py` uses "rq5-window-fill" with W = (D−1)τ+1. Two streams fill the same positions, so the empirical histories in T5b/T5e differ from T5a's NGRC windows.
- T5bde also puts its modules at the top level of `lpcstudy/`.
- Correction:
  - Use `rq5.origins.build_origins(..., length)` with a single stream label and lengths up to 2(D−1)τ+1.
  - Move `interventions`, `diagnosis`, `explain` and `policy` under `lpcstudy/rq5/`.
  - T5c commits to its "X-long" row, which is T5a's window.

**R-F4. T5a and T5bde do not provide the entry point T5f needs.** Section: T5cf §5 contract.
- The contract is `run(spec: RQ5Spec, seed_id, out) -> dict` returning `primary = {estimate, lower, upper, null, guard}`. T5a §2.1 has only CLI stages, and T5bde has nothing.
- T5a's frozen NGRC structure covers only its 8 cells at D = 7. T5f's T5a rows on rossler_hyper (D = 7 or 10) have no tuned NGRC.
- Correction:
  - T5a WP1 adds `RQ5Spec` and `run()`, and T5bde adds `run()` (primary = ΔF1_avg).
  - Either T5a WP4 tunes NGRC on rossler_hyper on DEV-1 before the freeze, or T5f drops T5a for rossler_hyper and lists that as a deviation.
  - T5f reads T5a's S1/S3/S4 outputs for the noise, library and horizon axes instead of re-running them.

**R-F5. Some T5b/T5e variations in T5f are undefined.** Sections: the T5cf §5 matrix and the T5bde §1 "Out".
- T5cf defers to "the T5b plan", but T5bde excludes the T5f variations.
- Correction: T5cf defines them now:
  - The CP enhancement is ×10 capped at 1e5: it is ×3.16 at 31623, and "n/a" at the 1e5 base, which is reported.
  - Cross-system for T5b/T5e is either "not run" (justified) or a defined leave-one-system-out.
  - θ at 5 % noise follows R-F6.

**R-F6. θ at 5 % noise: 0.3 is correct.**
- `admissible_thresholds(0.05)` returns (0.3, 0.5), because 3√2 · 0.05 = 0.212 > 0.2. θ = 0.2 is inadmissible there.
- Corrections:
  - T5bde adopts M13 in §8 and adds it to the owner approvals in §9.
  - Any valid-prediction time reported at 5 % uses θ = 0.3. That covers T5a S2/S3 and the T5f T5a rows; the general rule is the smallest admissible θ ≥ 0.2.
  - Changing θ confounds the noise effect. The T5f persistence comparator for the 5 % T5b/T5e rows should therefore be the 1 % base re-read at θ = 0.3 (admissible), reported beside the θ = 0.2 base.

**R-F7. Rössler θ handling has gaps.** T5bde handles the T5b primary correctly: θ = 0.2 is "not estimable", θ = 0.1 is supporting, and V1–V6 run at 0.1. Gaps:
- **T5d-B (§2.4 B)** uses stable failed held-out origins. Rössler has about 25 per seed at θ = 0.2. State either that Rössler T5d-B uses the θ = 0.1 population (supporting) or that it reads "not estimable" under a 50-origin guard.
- **§4.4** should say explicitly that the θ = 0.1 Rössler result never enters the primary ΔF1 average.
- **T5f** should state the same guard for Rössler at 0.5 %.

**R-F8. Oracle storage.**
- T5cf C2 writes the group moments (oracle), `profile_oracle` and the deployable inputs into one `rq5c/<system>.npz`. PDF §14 requires oracle quantities to be stored separately. Correction: split the file as T5a's `store.py` does, into `deployable.npz` and `oracle.npz`.
- T5a §2.1: `rule_weights` also returns "A4o" (oracle seeds). Route both A4o and A* to `oracle.npz`; the plan names only A*.

**R-F9. Seed refusal.**
- T5cf `tools/rq5_shift.py` (C2) has no refusal of CONF ids or the CONF path.
- T5cf §8 and T5a §4 say that no seed-handling code changes, yet each CLI adds a refusal path.
- Correction: write one refusal helper in `lpcstudy/rq5` (`resolve_dev_seed` plus the `lpc_contrib.py` pattern), used by every RQ5 CLI, with one owner review (LPC.PC.11). After the held-out runs, set DEV-10 to DEV-14 to `"used"` in the registry.

**R-F10. T5bde V2 is a fragile selection gate.** Section: T5bde §3, V2 and the selection rule.
- V2 allows 0 violations of `c2 ≤ c0 (1+1e-12)`. That assumes the multi-start, 30-iteration compiled program reproduces the 15-iteration baseline path to round-off.
- One flipped LM accept decision on the GPU can break it with no defect present, and the selection rule would then reject F2-30 and F2-60.
- Correction: make V2 a diagnostic. On a violation, trace that origin. Count it against the variant only if it is not an accept flip, or run the check on the CPU. Select the variant on V4 and V5.

**R-F11. T5d contradicts itself.** §2.4 A uses "2000 held-out origins", but WP6 says "run on the training seeds only". Correction: develop on DEV-1 to DEV-4, and report on DEV-10 to DEV-14 after the joint freeze.

**R-F12. The T5bde §4.7 reference has no path.** Name it: `lpcstudy-wt/run/phj-8c4633b/runs/dev/phj-DEV-1/phasej/` (preset phasej, 4000 test states). Since 8c4633b, the numerics changed only by an `allocation.py` docstring. Note that T5a and T5c use `phj-f701a47/.../full/`.

## Notes

**R-N1. Execution order.**
1. Shared WP1: origins, store, the refusal helper, `RQ5Spec`/`run()`, and the test-impact mapping.
2. One DEV-1 reproduction window: a `full` run for T5a R and T5c A4, and a `phasej` run for T5bde §4.7, both under R-B4.
3. CPU units in parallel: NGRC (T5a WP3–4), the T5bde modules and `shift.py`.
4. Development GPU runs on DEV-1 to DEV-4: T5bde WP3–4, T5a WP6, a T5c dry run, and the rossler_hyper gate.
5. Owner sign-offs: the margin, 5 %, b, class counts, θ at 5 %, and the Rössler variant.
6. The joint `rq5-freeze` (R-B3).
7. DEV-10 to DEV-14, one driver pass per seed (R-F1), on two slots, each seed once.
8. Each analysis once, then T5f from the frozen manifest.

**R-N2. Compute.**
- GPU: T5a ≈ 5.5 GPU-h, T5bde ≈ 2–3 GPU-h and T5c ≈ 15 GPU-h, about 23 GPU-h in total, or about 12 h of wall time on two slots. R-F1 and R-F2 remove most of the duplicated T5a/T5c core cells.
- Each RQ5 tool must take one of the two locks with `flock -n`, stop on exit 75, and never queue a second job on the same lock.
- Memory: T5a NGRC stage 2 at n_lib = 1e5 builds a 1e5 × 3000 float64 feature matrix (2.4 GB) plus its SVD factors, about 5–8 GB of RAM. Add a memory check.

**R-N3. T5a §2.4 says "U95 < 1.20 exactly when p < 0.05". That is false at the boundary** (#{Q* ≥ 1.2} = 500 with `np.quantile` linear interpolation). Define the reading by p < 0.05, and report U95 as a number.

**R-N4. Two tests compare the code with itself.** T5a R5 and T5bde T3 are refactor-equivalence checks. Label them regression guards (LPC.PC.21).

**R-N5. The DEVELOPMENT label text differs between plans.** Use `contribution.LABEL` in all of them.

**R-N6. PDF §14 records.** T5e should store each origin's selected action for each policy, and T5b each origin's LPC and empirical predictions. The §11 trade-off is optional; state that it is not built.

**R-N7. Disclosure.** The `pair` start of the PLP intervention uses ψ's training pairs, which are latent states from a separate trajectory. That is allowed, because it is not test truth. Add it to the latent-supervision disclosure.
