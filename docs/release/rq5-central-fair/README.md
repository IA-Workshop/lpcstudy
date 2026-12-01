# RQ5 Central Fair experiments: release package

These are the development results of the RQ5 test campaign (T5a to T5f) of the LPC study. The study asks whether four *local predictability conditions* (LPCs), computed from data at each state, can decide how to blend an analog forecaster with a physics-based one on chaotic systems.

**Label on every number in this package: DEVELOPMENT (DEV-10 to DEV-14): exploratory, not a hypothesis test; provisional thresholds.** Readings are quoted as stored. No sealed or confirmatory result appears here, and none should be placed beside these numbers.

## Contents

| File | For whom | What it is |
|---|---|---|
| [explainer.md](explainer.md) | Early undergraduates and newcomers | The full story from first principles, with worked examples and check questions |
| this README | Practitioners in forecasting, dynamical systems or ML | One-page summary, design and caveats |
| [figures/](figures/) | Both | The nine report figures (F1 to F9) |
| [data/](data/) | Anyone checking a number | The seven summary JSON files behind every value here, with `SHA256SUMS` |
| [Technical report](../../agent/notes/rq5/report.md) | Reviewers | All tables T0 to T22, sources by file and key, deviations D1 to D18 |

## Setup in brief

- **Systems:** Lorenz-63, Rössler and Chua's circuit (core), plus hyperchaotic Rössler (embedding dimension 7 and 10) as a sensitivity system. Scalar noisy observation; noise ρ as a fraction of σ_x; errors against the noise-free truth. 1 Lyapunov time (LT) = 30 steps.
- **Forecasters:** CP (context parroting, analog nearest-neighbour continuation from a library) and PLP (latent-state estimation plus integration of the known equations). The A5 hybrid blends them with a weight allocated from the LPCs: recurrence R, observability O, instability I, noise sensitivity N.
- **Baseline:** NGRC (ridge regression on delay taps and polynomial features), structure tuned on DEV-1 and α reselected per held-out seed. NGRC is model-free; A5 uses the true equations, so T5a compares complete systems and does not isolate the value of the LPCs.
- **Discipline:** design and tuning on DEV-1 to DEV-4; thresholds fixed 2026-11-15; code frozen at tag `rq5-freeze` (2026-11-17); each held-out seed DEV-10 to DEV-14 and each analysis run once, with write-once outputs and a software freeze check after every stage.
- **Inference:** seed-stratified block bootstrap (B = 10,000, block 5). H5a and H5b form a Holm family of two.

## Results

| Test | Question | Held-out values | Stored reading |
|---|---|---|---|
| Family | H5a and H5b after Holm | adjusted p_a 1.0000, p_b 0.0400 | `h5a_holds` False, `h5b_holds` False |
| T5a | Q = NMSE(A5)/NMSE(NGRC) at 1 LT, 1 % noise, library 10⁴: U95 < 1.20? | Q 2.516 / 1.974 / 1.126; U95 3.648 / 2.061 / 2.101 (L63 / Rössler / Chua) | U95 not below 1.20 (provisional margin), all three |
| T5b | LPC vs raw-history classifier of failure response category (macro-F1) | dF1 0.0190 (L63), 0.0078 (Chua); Rössler not estimable; dF1_avg 0.0134, lower 95 % 0.0027 | does not meet (criterion ≥ 0.05) |
| T5d | Shapley explanations of the allocator: faithful and stable? | fidelity 0.885 / 0.642 / 0.863; min pairwise seed stability 0.738 / 0.632 / −0.258 (need 0.8) | faithful True, stable False, all three |
| T5e | LPC vs empirical action policy at budget 0.25 | mean relative reduction 0.111 vs 0.149 (3-system average) | empirical better (avg, L63); LPC policy better (Rössler); not resolved (Chua) |
| T5c | Predict the direction of the oracle-weight shift | library 10⁴→10⁵: LPC 0.685 to 0.725 vs empirical 0.541 to 0.567; noise 1 %→2 %: 0.616 to 0.648 vs 0.543 to 0.637 | library: LPC higher on 5 of 5 seeds, all systems; noise: mostly no difference shown |
| T5f | Persistence of T5a, T5b, T5c, T5e readings over 10 to 15 variations each | T5a persists 81/165; T5b undetermined or none in either 236/280; T5c 255/405; T5e persists 48/220 | counts of stored readings |

**Reading.** A5 is less accurate than NGRC at the pre-set 1 LT horizon in all three systems (Q(h) falls below 1 only after about 3.2 LT in Rössler and 2.2 LT in Chua; F2). The LPC diagnostic gain is positive but about a quarter of the practical criterion. Explanations are faithful but not stable across seeds. The LPC action policy does not beat the empirical one. The strongest LPC signal is T5c: under a library change the LPC model predicts the direction of the w\* shift better than empirical and constant models on every seed and system. Under the T5f variations the T5a contrast mostly persists, while T5b and T5c readings are mostly undetermined or not clear in either condition.

## Caveats

- **Development, not confirmatory.** Five development seeds; provisional thresholds; no claim of a hypothesis test.
- **PLP intervention not validated.** No PLP candidate reached 10 % of failed origins improved by 5 %. The PLP side of T5b, T5d and T5e uses candidate G2, labelled "not validated".
- **Reduced T5b.** Rössler is not estimable (no class reaches 50 distinct states); Chua keeps categories A and D only. dF1_avg averages a four-class and a two-class macro-F1.
- **NGRC clipping.** Non-finite NGRC predictions are replaced by a 10 σ_x clip and counted (1,731 Lorenz-63 and 5,182 Chua entries of 4.8 million per system). The effect on Q was not computed.
- **T5f restart.** The first T5f run failed on an empty array (Rössler at 0.5 % noise has no failed origins). After an owner-approved fix to one function, recorded as AM-44, T5f was restarted once under tag `rq5-freeze-2`. SHA-256 manifests of the 1,066 earlier output files are identical before and after. One partial output had been printed before the fix; its values were not used.
- **Deviations.** All 18 are listed in the technical report (D1 to D18). No threshold, margin or rule was changed after a held-out result.

## Figures

| File | Caption |
|---|---|
| `F1_nmse_horizon.png` | NMSE of A5 and NGRC against horizon to 4 LT; 1 % noise, library 10⁴ |
| `F2_q_horizon.png` | Q(h) against horizon with the 1.20 margin and Q = 1 |
| `F3_valid_prediction_time.png` | Restricted mean valid prediction time against noise |
| `F4_nmse_noise.png` | NMSE at 1 LT against noise, library 10⁴ |
| `F5_nmse_library.png` | NMSE at 1 LT against library size, 1 % noise |
| `F6_confusion_matrices.png` | Row-normalized confusion matrices, LPC and empirical classifiers |
| `F7_substitute_t5d_fidelity.png` | Fidelity and deletion rate per system, 95 % intervals |
| `F8_reduction_budget.png` | Mean relative error reduction against action budget, four policies |
| `F9_substitute_direction_accuracy.png` | Direction accuracy at 1 LT per model; one point per seed |

## Provenance

- Code: tags `rq5-freeze` (commit 4ab2286; `code_commit` 6b74acd) and `rq5-freeze-2` (9ddfbc3, T5f only). Entry point `tools/rq5_heldout.py`.
- Frozen specifications: `docs/agent/notes/rq5/rq5-frozen.json` and `rq5-frozen-2.json`; amendments AM-1 to AM-44 in `docs/agent/notes/rq5/plan-master.md`.
- Data in this package are byte copies of `runs/dev/rq5/heldout/{family,t5a,t5b,t5c,t5d,t5e,t5f}/*_analysis.json`, `t5c_consistency.json` and `persistence_analysis.json`; check with `sha256sum -c data/SHA256SUMS` from inside `data/`.
- Protocol: "Central Fair Experiments" (the campaign protocol, kept outside the repository), as modified by `plan-master.md`.
