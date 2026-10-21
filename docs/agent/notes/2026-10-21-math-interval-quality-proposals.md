# Proposals to improve the quality of the interval results: H2a(ii) first, then H2b and H3c (WU-0032, DEC-0041)

- **Author:** applied-mathematician (claude-opus-5-5), 2026-10-21, branch `wu/def0022-power`.
- **Task:** DEC-0041 ("Accept, and propose new intervals to improve the quality of the results"), read as a request for proposals (DEC-0041 reading 2).
- **Status of everything below: EXPLORATORY, POST HOC.** This note changes no sealed CONF-1 verdict, no v3 band, level or rule, and no code (PRIME.2, VV.3). Every proposal applies only to the development extension or to a future pre-registered study (v4), after the owner's ruling.
- **Data used.**
  - **DEVELOPMENT** numbers come from these runs:
    - DEV-2 full: R5, n = 1000 test states, per-state dump, code 6f1a8c8;
    - DEV-1 pilot: R1, n = 500, dump;
    - DEV-1, DEV-3 and DEV-4 full: the development ensemble, code 3dec086, which is identical in `lpcstudy/` to freeze-1. These runs have stored `results.json` only, with no dump.
  - **Sealed CONF-1 intervals** are read as data from the traced findings (`2026-10-20-prelim-findings-conf1.trace.csv`). They are used only for power arithmetic, in §5 and in the "SE" column of the tables. Nothing here re-decides a sealed part. No sealed-run script or flag was used.
- **Scripts and logs:** `docs/agent/notes/2026-10-21-math-interval-quality-proposals/` (s1 to s9, `*.log`, `*.json`; reproduction in §10). CPU only, 4 threads or fewer, about 15 min in total, almost all of it the S6 simulation.

## 0. Summary

1. **Diagnosis.** The H2a(ii) interval is wide because of the 1/sqrt(n) floor of a correlation-scale estimand near zero.
   - The width is not caused by serial dependence. The moving-block bootstrap is not too wide, and the oracle noise does not cause it either.
   - The influence-function autocorrelations at lags 1 to 5 are at most 0.056, inside about ±2 SE (one SE is 0.032).
   - The bootstrap SD is the same for block lengths 1 to 40, within its own noise.
   - The bootstrap SE equals the iid influence-function SE to within ±7%. It also matches the spread between seeds: the ratio is 0.85 (zero part) and 1.09 (interior part), and both 95% ranges include 1.
   - Width law: W = 2 z σ1 / sqrt(n_domain), with σ1 = 1.04 to 1.09 for the zero parts and 0.97 to 1.22 for the interior parts. The observed order is 0.46 to 0.57 against the formal 0.5.
   - For a partial correlation near 0, no design-side variance reduction (control variates, extra controls, common random numbers, thinning, BC or studentized intervals, Fisher z) can lower SE ≈ σ1/sqrt(n). Only four things move the result: n, the allocation of α, the margin, or the estimand.
2. **Which parts the finding touches.** It matters for 4 of the 6 parts: the three zero parts and the Rössler interior part. On the development seeds these have point estimates of -0.06 to +0.07.
   - The Lorenz-63 and Chua interior parts have a development partial correlation of about 0.14 to 0.25. That is a decided effect; they are refutable at n = 1000 and could not pass at any n.
   - So the problem is power to *pass* where the truth is near zero.
3. **Recommended (for v4 or a labeled development extension; owner's ruling needed).**
   - **(A) More test states through pre-registered replicate realizations** (k seeds per system, pooled per system with random effects), with the oracle draw count M scaled as about sqrt(n). k = 4 (n = 4000) gives a part pass probability of at least 0.95 at ρ = 0 for every part. It gives 0.75 (current rule) or 0.83 (TOST) for the Rössler system's joint pass at the development values. Cost: 0.64 to 0.77 GPU-h per seed for all three systems.
   - **(B) Decide every primary by two one-sided tests (TOST) at α' = 0.05/3**: the 1 − 2α' = 96.67% interval in place of the two-sided 98.33% one. This is exactly the Bonferroni family-wise level for the "supported" claims, which the current rule over-satisfies by a factor 2. It makes intervals 11% narrower, worth 1.27 times the states, at no cost.
   - Optional: a 3-look group-sequential version of (A), which needs on average 20% to 40% fewer seeds where the truth is near 0. A wider margin (0.15) only as a pre-registered *sensitivity* in v4.
4. **Other primaries.**
   - H2b has no structural power problem: its deciding bounds sit 2.8 to 10 SE from the edge.
   - H3c has a power problem of a different kind. On Lorenz-63 and Chua, 1% of states carry 55% to 66% of the A4 MSE and 79% to 86% of the bootstrap variance. On top of that, a fitted-rule (between-seed) variance that the state bootstrap does not see: SD ratio 1.47, 95% range [1.01, 2.68]. More test states help only partly.

## 1. What limits the H2a(ii) interval (diagnosis, DEVELOPMENT)

### 1.1 Reproduction (code verification of the tools used here)

`s1_reproduce.py` calls the run's own `h2a_part_ii` on the DEV-2 dump with the run's seed. It reproduces the stored estimates and intervals of all 6 parts **bitwise**.

The fast bootstrap used below takes the partial correlation from the precision matrix of the weighted moment matrix of [1, Q, t, Λ̃]. With the production resample indices it matches the production interval to at most 2.2e-15 on all 12 parts: DEV-2 at B = 2000 and DEV-1 pilot at B = 500 (`s2.log`, "fastchk").

Identity used: the 2×2 block of S⁻¹ is the inverse of the Schur complement, which is the residual cross-product matrix of (t, Λ̃) after least squares on [1, Q]. So -P_tv / sqrt(P_tt P_vv) is the partial correlation. This step is **correct**.

### 1.2 Width law and convergence in n (skill convergence-study; QoI = MBB interval width at 1 − 0.05/3, refinement = n)

Contiguous sub-samples of DEV-2 give 4, 2 and 1 segments at m = 250, 500 and 1000. Same rule: block 5, B = 2000, scratch seed `make_rng(20261021, "wu0032-sub", ...)`.

| part (DEV-2) | W(250) | W(500) | W(1000) | observed order p, 250→1000 (formal 0.5) | W·sqrt(m), m = 250 / 500 / 1000 |
| --- | --- | --- | --- | --- | --- |
| Lorenz-63 zero | 0.304 | 0.210 | 0.155 | 0.49 | 4.81 / 4.70 / 4.89 |
| Lorenz-63 interior | 0.373 | 0.258 | 0.170 | 0.57 | 5.89 / 5.78 / 5.38 |
| Rössler zero | 0.316 | 0.226 | 0.164 | 0.48 | 5.00 / 5.06 / 5.17 |
| Rössler interior | 0.415 | 0.307 | 0.221 | 0.46 | 6.56 / 6.88 / 6.98 |
| Chua zero | 0.320 | 0.224 | 0.153 | 0.53 | 5.06 / 5.02 / 4.83 |
| Chua interior | 0.379 | 0.274 | 0.191 | 0.50 | 6.00 / 6.12 / 6.04 |

- The observed order is consistent with 1/sqrt(n). Each level averages only 4, 2 or 1 segments, so p carries about ±0.05 of noise.
- The bootstrap Monte Carlo error of an endpoint is 0.001 to 0.006 (the stored `ci_mc_se` of DEV-2). That is small against these widths.
- Per sqrt(total n), the production widths are 4.89 to 5.22 (zero parts) and 5.72 to 7.07 (interior parts). The DEF-0022 synthetic design coefficients of 4.76 and 5.10 therefore **understate** the real widths: by 3% to 10% for the zero parts and by up to 39% for the Rössler interior part.

The reason is non-normality, not dependence. The Rössler interior σ1 is 1.22; the normal-theory value is about 1.0, giving a Fisher SE of 0.038 against a bootstrap SD of 0.046. The iid influence-function SE (0.0465) matches the bootstrap, so the extra width comes from the heavy-tailed logit w* and not from serial correlation.

Planning parameter: σ1 = SD(r̂)·sqrt(n_domain), from the DEV-2 block-5 bootstrap SD.

| | Lorenz-63 | Rössler | Chua |
| --- | --- | --- | --- |
| σ1, zero part | 1.053 | 1.088 | 1.044 |
| σ1, interior part | 0.974 | 1.217 | 1.017 |
| Interior fraction | 0.687 | 0.704 | 0.694 |

### 1.3 Dependence: is the moving-block bootstrap too wide?

No (`s2.log`).

- **Influence function.** IF_i = u_i v_i − r(u_i² + v_i²)/2 on the time-ordered domain. Its autocorrelation at lags 1 to 5 has a largest absolute value of 0.007 to 0.056 across the 6 DEV-2 parts. The white-noise SE is 1/sqrt(1000) = 0.032.
- **Block length.** The bootstrap SD for block lengths 1, 2, 5, 10, 20 and 40 varies without trend, within the noise of the MBB variance estimator. That noise is about sqrt(4ℓ/(3n)), which is 23% at ℓ = 40. For Lorenz-63 zero, for example, block 1 gives 0.0311, block 5 0.0333 and block 40 0.0317.
- **Analytic SEs.** Block-5 SD over iid IF SE = 0.96 to 1.07. HAC (Newey–West, lag 5) over iid = 0.96 to 1.03.
- **Between seeds** (`s3.log`). The SD of the four DEV point estimates over the bootstrap SE, pooled over systems, is 0.85 (zero, 95% [0.58, 1.55], 9 df) and 1.09 (interior, [0.75, 1.99]). Random-effects τ is 0 to 0.037, and Cochran's Q has p ≥ 0.14. So the state bootstrap neither over- nor under-states the replication variance of H2a(ii) by a detectable amount.

Assumption: DEV-2 was produced by the code at 6f1a8c8, not freeze-1. Its stored bootstrap SEs agree with those of the freeze-1 code seeds DEV-1, DEV-3 and DEV-4 to within 7% part by part. For example, for Lorenz-63 zero, DEV-2 gives 0.0323 and DEV-1, DEV-3 and DEV-4 give 0.0312, 0.0308 and 0.0311. The per-state conclusions are taken to carry over; that is not verified on freeze-1 dumps (study D-B in §8 does it).

### 1.4 Oracle Monte Carlo attenuation (a bias toward "pass")

w* is computed from M = 200 noise draws. The dump stores w* from the two 100-draw halves A and B. Under classical measurement error that is independent of Λ̃ given the seeds, the partial correlation is attenuated by sqrt(reliability).

| part (DEV-2) | A/B agreement of the target | reliability, M = 100 | Spearman–Brown, M = 200 | attenuation at M = 200 | M = 50 |
| --- | --- | --- | --- | --- | --- |
| zero (indicator) | 0.895 to 0.910 | 0.76 to 0.78 | 0.86 to 0.88 | 0.93 to 0.94 | 0.78 to 0.80 |
| interior (logit) | 0.88 to 0.91 (domain agreement) | 0.87 to 0.92 | 0.93 to 0.96 | 0.96 to 0.98 | 0.88 to 0.92 |

The direct check, mean(r_A, r_B)/r_200, is informative only where |r| is large: 0.936 for Lorenz-63 interior (95% MBB [0.76, 1.16]) and 0.958 for Chua interior ([0.84, 1.10]) (`s9.log`). This is consistent with the attenuation, but imprecise because the interior domain differs between the halves.

**Consequence: a validity condition for any larger-n design.** At the band edge |ρ| = 0.1, the attenuation lowers the expectation by about 0.1(1 − a) ≈ 0.007 for the zero part. The UQ-budget rule asks for a numerical row of at most 1/10 of the half-width, which here is z σ1/sqrt(n).

- With κ = 100(1/R₁₀₀ − 1) ≈ 28 to 32 for the zero part, a(M) ≈ 1 − κ/(2M), and the rule needs **M ≥ 0.5 κ sqrt(n)/(z σ1) ≈ 6.4 sqrt(n)**.
- That is about 200 at n = 1000 (the design is exactly at the limit), 405 at n = 4000 and 810 at n = 16 000.
- If M is held at 200 while n grows to 4000, the size of the "pass" claim at the edge rises from the nominal 0.0083 to about 0.024 under the current rule, and from 0.0167 to about 0.044 under TOST. These are normal approximations with a = 0.93.
- **Trading M for n (for example M = 50 to fund four times the states) is therefore not admissible.**

### 1.5 Iterative (LM) error

The DEV-0 doubling study (`docs/study/lm_doubling_dev0_report_v3.md`, table in section 3) classes the H2a(ii) parts as follows:

- **N:** Lorenz-63 zero, Rössler zero, Rössler interior. The 15-iteration error is certified below 1/10 of the half-width.
- **U:** Lorenz-63 interior, Chua zero, Chua interior. Not certified, with no supported size: the d1 and d2 columns there are 0.015 to 0.047 (DEV-0 pilot), of the order of the sampling half-widths.

The LM row does not shrink with n. A design that halves the sampling half-width must also certify, or reduce, the LM row (more iterations in the oracle path), or it will be labeled unverified (PRIME.3, NVVUQ.9).

## 2. Candidates

All numbers are DEVELOPMENT planning values, under the normal approximation r̂ ~ N(ρ, σ1²/n_dom) with σ1 from §1.2 (`s4.log`). S6 checks this approximation against the actual percentile bootstrap. The "assumed" true values are 0, 0.02 and 0.05, plus the pooled development estimate (dev-pooled, §2.1).

### 2.1 (1) More test states

**What changes.** n_test grows from 1000 to n. Either:

- (a) **k replicate realizations** (seeds) of the full preset, combined per system by an inverse-variance (fixed) and DerSimonian–Laird (random) mean of the k partial correlations with a z = 2.394 interval; or
- (b) a larger test split in one run. This is a new preset value of `n_test`, which is a code and config change and needs a unit.

**Validity.**

- The states are effectively independent at the current spacing (§1.3), so n_eff ≈ n.
- M must grow as about 6.4 sqrt(n) (§1.4).
- The LM row must be certified (§1.5).
- Under (a), the estimand becomes the **realization-averaged** partial correlation. That is arguably the better scientific target, but it is a change and must be pre-registered; τ must be reported.

**Gain.** n_total needed for P(part passes) ≥ 0.8, current rule:

| part | ρ = 0 | ρ = 0.05 | dev-pooled ρ | P(pass) at n = 1000 / 4000, ρ = 0 |
| --- | --- | --- | --- | --- |
| Lorenz-63 zero | 1 499 | 4 647 | 1 503 (ρ 0.002) | 0.46 / 1.00 |
| Rössler zero | 1 599 | 4 957 | 4 009 (ρ −0.044) | 0.39 / 1.00 |
| Chua zero | 1 472 | 4 564 | 3 574 (ρ −0.044) | 0.47 / 1.00 |
| Rössler interior | 2 840 | 8 804 | 2 941 (ρ 0.009) | 0.00 / 0.95 |
| Lorenz-63 interior | 1 866 | 5 783 | unreachable (ρ 0.17) | — |
| Chua interior | 2 014 | 6 244 | unreachable (ρ 0.21) | — |

- Joint pass of both parts per system, at dev-pooled values and the current rule: Rössler 0.00, 0.23, 0.75 and 0.98 at n = 1000, 2000, 4000 and 8000. Lorenz-63 and Chua are 0 at every n, because their interior parts are decided effects.
- **Development demonstration (no new run; `s3.log`, `s3_freeze1.log`).** Pooling the existing full runs, per system, at z = 2.394 gives the table below.

| part | 4 seeds DEV-1 to DEV-4, fixed [random] | 3 freeze-1-code seeds DEV-1, DEV-3, DEV-4, fixed [random] |
| --- | --- | --- |
| Lorenz-63 zero | [−0.035, 0.040] [−0.047, 0.052] | [−0.037, 0.048] [−0.063, 0.074] |
| Rössler zero | [−0.086, −0.003] | [−0.086, 0.010] |
| Chua zero | [−0.083, −0.004] | [−0.087, 0.003] |
| Rössler interior | [−0.040, 0.057] [−0.060, 0.072] | [−0.049, 0.060] [−0.089, 0.089] |
| Lorenz-63 interior | [0.125, 0.222] | [0.098, 0.213] |
| Chua interior | [0.158, 0.256] | [0.133, 0.248] |

These are DEVELOPMENT, exploratory, and not a hypothesis test. At about 4000 states, every near-zero part has an interval inside (−0.1, 0.1). The Lorenz-63 and Chua interior parts lie above 0.1 (4 seeds), or nearly so (Lorenz-63 with 3 seeds: lower end 0.098). That is the decisiveness the study lacks at n = 1000. These pooled intervals are not to be shown beside, or compared with, the sealed result.

**Cost.**

- (a) 0.64 to 0.77 GPU-h per seed for all three systems: the DEV-1, DEV-3, DEV-4 and DEV-2 full runs took 2319 to 2777 s (`run.meta.json`). k = 4 is about 2.6 to 3.1 GPU-h. On CPU the full preset took 15 555 s per seed.
- Scaling M to 400 for the test split only doubles the oracle work of 1000 of about 17 000 oracle states per system: about +6% of a run, under the assumption in the next item.
- (b) Marginal cost is about +6% of a run per extra 1000 test states. This is an **assumption**: run time proportional to the number of oracle states, about 17 000 per system (4000 core plus about 13 sweep cells × 1000). It is not measured.

**Post-hoc risk.** Low if k (or n) and M are fixed in v4 before any run. It is high if seeds are added until a part passes: that is sampling to a foregone conclusion, and it is excluded unless done by (6).

**Recommendation.** **Yes, primary**, as route (a), with M scaled.

### 2.2 (2) A wider equivalence margin

**What changes.** The band becomes (−m, m) with m = 0.15 or 0.2.

**Scientific meaning.** ρ_partial² is the share of the seed-residual variance of the target that Λ̃ explains:

- m = 0.1 means at most 1%;
- m = 0.15 means at most 2.25%;
- m = 0.2 means at most 4%.

A decision-scale check (§2.5, estimand G) shows the following:

- On Rössler, instability changes the MSE of a seed-only weight rule by −0.10%, 98.3% CI [−0.36%, +0.14%]. That practical negligibility would support a wider correlation margin there.
- On Lorenz-63 and Chua, G is undetermined at n = 1000: CI [−8.5%, +8.8%] and [−17.7%, +34.5%].

So no decision-scale argument yet fixes m for all three systems. My reading: 0.15 is defensible as "small" (2.25% of residual variance; between Cohen's small 0.1 and medium 0.3). 0.2 is not "near zero" for a separation claim.

**Gain** (n for P ≥ 0.8 at ρ = 0):

| margin | zero parts | interior parts |
| --- | --- | --- |
| 0.15 | 654 to 711 | 829 to 1 262 |
| 0.2 | 368 to 400 | 466 to 710 |

Compare 1 472 to 2 840 at 0.1.

**Post-hoc risk: high.** Any margin chosen now is chosen after the sealed intervals were seen. It may therefore appear only as a **pre-registered sensitivity in v4**, with 0.1 kept as the primary. It is never applied to CONF-1.

**Recommendation.** Sensitivity only.

### 2.3 (3) TOST at the same band

**Exact relation.** Let α' = 0.05/3.

- The current rule passes a part iff the two-sided (1 − α') percentile interval lies inside (−0.1, 0.1). That is two one-sided tests, each at level α'/2 = 0.0083.
- TOST at level α' passes iff the (1 − 2α') = 96.67% interval lies inside the band, with z = 2.128 against 2.394.
- The intersection–union argument (all parts and all systems must pass) needs no further correction. So TOST at α' gives P("supported") ≤ α' per hypothesis, and ≤ 0.05 over the three primaries by Bonferroni. The current rule gives ≤ 0.025.
- The fail claim then has error α' per part, against α'/2 now. v3 §7 already states that the error of "not supported" is not controlled.
- The same holds for the one-sided bands of H2b and H3c: their deciding bound is now an α'/2 one-sided bound.

**Gain.** Width ×0.889 (observed 0.866 to 0.911 on the 12 dump parts), which is equivalent to ×1.266 in n. P(part passes) at ρ = 0 and n = 1000 rises by 0.13 to 0.20 (table in `s4.log`).

**Simulation** (S6; C7 design of the WU-0006 harness; truth on the edge ρ = 0.1, or ρ = 0; B = 1000; R = 10 000 at n = 1000 and 2 500 at n = 4000; MC SE shown):

In each cell: P(pass), ± its Monte Carlo SE, and the mean width.

| n, φ, truth | R | P0 current (98.33% percentile) | P1 TOST (96.67% percentile) | P2 HAC-normal TOST | P3 Fisher iid TOST |
| --- | --- | --- | --- | --- | --- |
| 1000, 0, edge 0.1 (size; nominal P0 0.0083, others 0.0167) | 10 000 | 0.0118 ± 0.0011, W 0.148 | 0.0195 ± 0.0014, W 0.132 | 0.0189 ± 0.0014 | 0.0184 ± 0.0013 |
| 1000, 0, ρ = 0 (power) | 10 000 | 0.561 ± 0.005 | 0.696 ± 0.005 | 0.693 ± 0.005 | 0.692 ± 0.005 |
| 1000, 0.3, edge 0.1 (size) | 10 000 | 0.0116 ± 0.0011, W 0.159 | 0.0224 ± 0.0015, W 0.142 | 0.0206 ± 0.0014 | **0.0284 ± 0.0017** |
| 1000, 0.3, ρ = 0 (power) | 10 000 | 0.423 ± 0.005 | 0.577 ± 0.005 | 0.570 ± 0.005 | 0.648 ± 0.005 (invalid: size) |
| 4000, 0, edge 0.1 (size) | 2 500 | 0.0084 ± 0.0018, W 0.074 | 0.0180 ± 0.0027, W 0.066 | 0.0172 ± 0.0026 | 0.0164 ± 0.0025 |
| 4000, 0, ρ = 0 (power) | 2 500 | 1.000 | 1.000 | 1.000 | 1.000 |

At n = 4000 the sizes are at nominal within MC error, so the tail undercoverage of the percentile bootstrap shrinks with n.

At n = 1000 the percentile bootstrap is mildly liberal at the tail, about 1.2 to 1.4 times nominal (DEF-0020). TOST inherits this; at n = 4000 the excess is within MC error. The HAC-normal TOST behaves the same and is a useful cross-check. The iid Fisher interval is **invalid under dependence** (φ = 0.3).

**Cost.** None.

**Post-hoc risk.** Changing the level now would be post hoc, so this is for v4 only.

**Recommendation.** **Yes**, for all three primaries in v4.

### 2.4 (4) Variance reduction

| idea | finding (DEVELOPMENT) | verdict |
| --- | --- | --- |
| Paired, common-random-number or control-variate design | r̂ is already a within-state statistic, and no auxiliary with a known mean is correlated with IF = uv. Adding controls lowers the target's residual variance, but a partial correlation is standardized by it: at ρ ≈ 0, Var(r̂) ≈ E[u²v²]/n for independent standardized u and v, whatever R² the controls have. | no gain (**correct** as a statement for ρ ≈ 0; at |ρ| > 0 the factor (1 − ρ²)² only helps) |
| Use more of the trajectory (denser states) | IF autocorrelation is about 0 at the current spacing, so a denser spacing would add states. But cost is driven by states × M oracle draws, not by trajectory length, so a denser spacing buys nothing that (1) does not, and it adds dependence. | not recommended |
| Block length rule | SD is flat in ℓ = 1 to 40 within noise. Block 5 is adequate; with autocorrelation about 0, a longer block only adds variance to the variance estimate (an automatic rule was not computed). | keep block 5 |
| Bias-corrected (BC) percentile | \|z0\| ≤ 0.10 on DEV-2; the endpoints move ≤ 0.005; no width change. | no gain |
| Studentized or HAC-normal | Same width as the percentile interval at the same level (S6 synthetic: 0.1325 against 0.1322 at 96.67%; DEV-2: HAC SE over bootstrap SD 0.96 to 1.03); coverage in §2.3. | cross-check only |
| More oracle draws M | Removes the attenuation bias (§1.4), not the SE. | required with (1), not a gain |

### 2.5 (5) A different estimand

- **Fisher z.** Percentile intervals are equivariant under monotone maps, so the z-scale interval is exactly the image of the r-scale one. The band maps to ±atanh(0.1) = ±0.1003. **Nothing changes.**
- **Pooled across systems.** It would narrow the width by 1/sqrt(3), but it answers another question, conflicts with the per-system intersection–union rule, and the interior parts are heterogeneous (dev-pooled 0.17, 0.01, 0.21). **Not recommended.** It may be reported.
- **Pooled across realizations** (per system) is §2.1 (a).
- **Decision-scale separation G** = mean V(w_S)/mean V(w_S+Λ) − 1. This is the relative oracle MSE cost of ignoring Λ̃ once the seeds are known: curvature-weighted least-squares weight rules, cross-fitted over 5 folds, MBB conditional on the fits (`s5.log`).

| system | DEV-2 G, 98.3% interval | DEV-1 pilot G, 98.3% interval |
| --- | --- | --- |
| Rössler | −0.10% [−0.36%, +0.14%] | +0.11% [−0.31%, +0.74%] |
| Lorenz-63 | −0.75% [−8.5%, +8.8%] | — |
| Chua | +3.4% [−17.7%, +34.5%] | — |

On Lorenz-63 and Chua, G is wide because a few states dominate the MSE (§4.2). G puts the separation claim on the scale that matters for allocation, but it is not a precision fix. **Recommend: a reported secondary in v4.**

### 2.6 (6) Sequential or adaptive n

**What changes.** Looks are taken after 1, 2 and 4 seeds (n = 1000, 2000 and 4000). Each one-sided test of TOST uses O'Brien–Fleming-type bounds at α'. Stop at a look when the interval at that look's z lies inside the band (pass) or entirely outside it (fail).

- Calibrated bounds: z = 4.281, 3.027 and 2.140. Size 0.01667, simulation MC SE 0.00009, 2 000 000 paths, `make_rng(20261021, "wu0032-gs")`.
- The final bound costs 0.6% of width against the fixed-n TOST (2.128).

**Gain** (normal model, 200 000 paths per row): P(pass) equals that of fixed n = 4000 to within 0.003.

| case | E[n] | fixed design |
| --- | --- | --- |
| zero parts at ρ = 0 | 2 420 to 2 560 | 4000 |
| Rössler interior at ρ = 0 | 3 910 | 4000 |
| Lorenz-63 and Chua interior at dev-pooled ρ | 2 310 to 3 160, ending in fail (0.97 to 1.00) | 4000 |

**Validity.**

- The looks, bounds and seed order must be pre-registered. The interim decision may depend only on the interim intervals.
- The look is per system, but seeds run all systems at once. So the saving is realized only if a system can stop while the others continue, which is a `--systems` subset run (that option exists).

**Cost saving.** About 20% to 40% of GPU-h against fixed k = 4.

**Recommendation.** An optional add-on to (1).

## 3. Comparison table and ranking

| # | candidate | what changes | width or n effect (DEVELOPMENT) | validity conditions | cost | post-hoc risk | recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | More states through k replicate seeds, pooled per system (random effects) | n → 1000k; estimand realization-averaged | width ∝ 1/sqrt(k), verified p ≈ 0.5; k = 4: every part ≥ 0.95 at ρ = 0, Rössler joint 0.75 (0.83 with TOST) | M ≈ 6.4 sqrt(n); LM row certified; τ reported; k fixed in advance | 0.64 to 0.77 GPU-h per seed; with M = 400 about 2× on the test oracle | low if pre-registered | **1 (with 3)** |
| 3 | TOST at α' = 0.05/3 | 96.67% in place of 98.33% intervals for all primaries | width ×0.889, n-equivalent ×1.27 | same bootstrap; tail undercoverage 1.2 to 1.4× nominal inherited | none | low for v4; post hoc if applied now | **1 (with 1)** |
| 6 | Group-sequential over seeds (3 looks, OBF) | stop early on pass or fail | E[n] −20% to −40% at the same power | pre-registered looks and order; per-system subset runs | saves GPU-h | low if pre-registered; very high if ad hoc | 2 |
| 2 | Wider margin 0.15 (sensitivity) | band (−0.15, 0.15) | n for 0.8 at ρ = 0: ÷2.2 | substantive justification; never on CONF-1 | none | **high** | 3 (sensitivity only) |
| 5 | Decision-scale G (secondary) | new reported estimand | Rössler ±0.25%; Lorenz-63 and Chua uninformative | cross-fitting; heavy tails | none (dump data) | moderate | 4 (report only) |
| 4 | Variance reduction (control variates, thinning, BC, studentized, block rule) | — | no gain found (±7%) | — | — | — | not recommended |
| 5' | Fisher z; pooling across systems | — | none; or a different question | — | — | — | not recommended |
| — | Reduce M to buy states | — | attenuation biases toward pass: at M = 50 and n = 4000 the edge size of the current rule is about 0.14 against the nominal 0.0083 (normal approximation, a = 0.78) | — | — | — | **excluded** |

## 4. The other primaries

Sealed-interval arithmetic for power only (`s8.log`) uses SE = width/(2·2.394). The development planning values come from the 4-seed random-effects summaries (`s3.log`).

### 4.1 H2b: no structural issue

- Distance of the sealed deciding bounds from 0 (power arithmetic only): noise part 7.5 to 10.0 SE; library part 2.8 to 4.5 SE.
- Development single-seed pass probability: 1.00 for every system and part, except Chua (ii) at 0.82 (n = 1000). That rises to 0.94 at 2000 and 0.98 at 4000.
- **Finding.** For H2b(i), the between-seed SD over the bootstrap SE is 1.52, 95% [1.05, 2.78], driven by Rössler (DEV-1 0.114 against 0.20 to 0.23 elsewhere; Q p < 0.001). The state bootstrap does not see the per-realization variation of the noise-sweep cells (the estimator is retrained per ρ). It is worth reporting as a limitation; it does not threaten the verdict at these margins.
- TOST (3) would apply uniformly.

### 4.2 H3c: a power issue of a different kind (two inconclusive systems)

- **Sealed-interval arithmetic** (power only):
  - Lorenz-63: the upper bound lies 0.60 SE above 1.05 (SE 0.133).
  - Chua: 0.67 SE above (SE 0.018).
  - Rössler: 1.64 SE below.
- **Cause 1: heavy tails** (DEV-2, `s7.log`, `s7b.log`).
  - On Lorenz-63 the top 1% of states (10) carry 55% of the A4 MSE and 79% of the bootstrap variance of the ratio. On Chua, 66% and 86%. On Rössler, 17% and 59%.
  - Hill tail estimates on the top 20 to 100 states are 0.4 to 1.3 for Lorenz-63 and Chua. The 10 σ_x clip bounds the support, so the variance is finite. Even so, the interval rests on about 10 to 50 tail events, and the percentile bootstrap of a ratio of means is unreliable there (the DEF-0020 C4 row is already liberal).
- **Cause 2: fitted-rule variance.**
  - The between-seed SD over the bootstrap SE is 1.47, 95% [1.01, 2.68]. τ is 0.107 (Lorenz-63) and 0.037 (Chua).
  - The H3c interval conditions on the fitted A4 and A5 (by design), so this variance is not in it, and more test states do not remove it.
  - Development single-seed P(pass):

| system | n = 1000 | n = 4000 | n → ∞ |
| --- | --- | --- | --- |
| Lorenz-63 | 0.58 | 0.88 | 0.99 |
| Chua | 0.37 | 0.69 | 0.93 |

- **Proposals for H3c (v4).**
  - (i) TOST (3).
  - (ii) Replicate realizations (1). This averages the fitted-rule variance and makes the estimand "the expected regime cost over realizations".
  - (iii) A Rao–Blackwell-type replacement of the realized 4-draw squared error by mean_j V_i(w_ij) from the 200-draw oracle moments. It narrows the interval by only 7% to 15% (Lorenz-63 0.397 → 0.341, Chua 0.138 → 0.129). It is a **different estimand**, because weight and error share the draw's noise (the mean of V(w) over the realized A4 MSE is 0.81 to 0.95). Not recommended as primary.
  - (iv) A pre-registered tail decomposition reported beside the ratio: the ratio on the bulk, and the count and share of tail states.

## 5. Uncertainty budget for H2a(ii) (skill uq-budget; QoI = partial correlation, Lorenz-63 zero part shown, DEVELOPMENT DEV-2 full)

| Source | Type | How estimated | Size (correlation units) | In the reported interval? |
| --- | --- | --- | --- | --- |
| Oracle Monte Carlo (M = 200) | aleatory, as a bias | A/B halves, Spearman–Brown (§1.4) | factor 0.93 to 0.94; ≤ 0.007 at the edge ρ = 0.1; about 0 at ρ ≈ 0 | no; ≈ 1/11 of the half-width 0.077: at the 10× limit |
| Sampling of test states | aleatory | MBB block 5, B 2000 | half-width 0.077 (interior parts 0.088 to 0.112) | yes |
| Bootstrap Monte Carlo | numerical | stored `ci_mc_se` | 0.0022 / 0.0026 (all parts 0.001 to 0.006) | no; ≤ 1/15 of the half-width on every part |
| Discretization (RK4) | numerical | V6 (max deviation 3.6e-5 σ_x over 1 LT); the QoI is defined on the discrete map | not estimated on the QoI; argued negligible | no |
| Iterative (LM, 15 iterations) | numerical | DEV-0 doubling (§1.5) | class N for this part (S hw 0.0073); U on 3 of 6 parts | no |
| Round-off | numerical | float64; two algorithms agree to 2e-15 (§1.1) | < 1e-14 | no |
| Realization (library, network) | aleatory, between seeds | 4 seeds; τ (DL) | τ 0.027 (Q p 0.16); pooled SD ratio 0.85 [0.58, 1.55] | no (one realization per run) |
| Model form (exact model, three systems, scalar observable) | epistemic | not estimated (v3 §8) | — | no |

- Level: 1 − 0.05/3, two-sided percentile.
- Dependence assumption: moving blocks of 5 states. The influence-function autocorrelation is about 0 (§1.3), so the assumption is not binding.
- Seed: DEV-2 (code 6f1a8c8), DEVELOPMENT.

## 6. Proposed rules for v4 (text for the owner; nothing applied)

1. **Sample.** For each system, k = 4 independent realizations (seeds fixed in advance) of the full preset, with M = 400 oracle draws. Each H2a(ii) part is the random-effects (DerSimonian–Laird) mean of the k per-realization partial correlations, with τ and Q reported.
2. **Level.** Every primary is decided by two one-sided tests at α' = 0.05/3: pass iff the (1 − 2α') percentile interval lies inside the band, or on the predicted side of the bound. Fail and inconclusive are as in v3 §7.
3. **Margin.** The H2a(ii) band stays (−0.1, 0.1). A sensitivity at (−0.15, 0.15) is reported with no verdict weight.
4. **Optional.** Three looks at k = 1, 2 and 4, with O'Brien–Fleming bounds of z = 4.281, 3.027 and 2.140 per one-sided test.
5. **Reported secondaries.** The decision-scale G; for H3c, the tail decomposition.

## 7. What the owner needs to rule on

1. Whether to adopt (A) replicate realizations with scaled M, and (B) TOST at α' = 0.05/3, as the v4 design for the primaries. This is a v4 amendment, outside the sealed CONF-1 analysis.
2. Whether a margin sensitivity at 0.15 is wanted in v4. Its justification is §2.2; it is post hoc by construction and never applied to CONF-1.
3. Whether to run the development studies of §8, which need GPU time under LPC.AUTH.3.
4. Whether to register more development seeds beyond DEV-0 to DEV-4, needed for k > 3 on freeze-1 code without reusing DEV-0 or DEV-2.
5. For H3c: whether the fitted-rule (between-seed) variance should enter the v4 interval, which means replicate realizations.

## 8. How to run each as a labeled development study

Every output carries `DEVELOPMENT (DEV-n)`, is reported per system, and is never placed beside the sealed result. Only `tools/run_preset.sh` is used, under the GPU lock, from a clean worktree at freeze-1 code (develop 3dec086 or later with `lpcstudy/` unchanged).

- **D-A, pooled realizations (done; no GPU).** `python s3_seeds.py DEV-1,DEV-3,DEV-4` on the existing ensemble runs; table in §2.1. The 4-seed version adds DEV-2, which is older code; it is a sensitivity only.
- **D-B, per-state diagnostics on freeze-1 code (about 1.3 to 1.5 GPU-h).**
  - Commands:
    - `tools/run_preset.sh full DEV-3 runs/dev/wu0032-dev3 --states-dump`
    - `tools/run_preset.sh full DEV-4 runs/dev/wu0032-dev4 --states-dump`
  - Then s2 (σ1, autocorrelation, block sweep), s9 (attenuation), s5 (G) and s7 (H3c tails) with `DEV2` pointed at the new runs.
  - Results must be bitwise those of `ens-DEV-3` and `ens-DEV-4` except one provenance leaf (`--states-dump` help text). That is a reproducibility check for free.
- **D-C, M scaling (needs a unit).** An M = 400 variant needs a preset or config option for `n_oracle_draws`; none exists on the command line. A planner unit would add it. Then D-B is rerun on one seed to measure the attenuation change and the GPU-hour cost of M.
- **D-D, larger single-run n (needs a unit).** A preset with `n_test` = 4000 (`config.py:172`), one DEV seed, to measure the marginal cost per 1000 test states. This replaces the +6% assumption of §2.1.
- **D-E, group-sequential rehearsal (no GPU).** Apply the look rule of §6.4 to D-A and D-B in seed order DEV-1, DEV-3, DEV-4 (and a registered DEV-5), and record E[n] and the decisions per system.

## 9. Limits of this note

- **Per-state data.** Every per-state statistic (σ1, autocorrelation, attenuation, G, H3c tails) comes from one realization, DEV-2 at pre-freeze code, plus the DEV-1 pilot. Only the stored intervals cover freeze-1 code (§1.3 assumption).
- **Normal approximation.** Pass probabilities and required n rest on it. S6 checks it on a synthetic design, where the percentile bootstrap at ρ = 0, n = 1000 passes 0.561 (TOST 0.696) against 0.58 (TOST 0.72) by the normal formula with the simulated SE (σ1 = 0.99). The formula is optimistic by about 0.02, and the n in §2.1 should be read as about +10%.
- **"Dev-pooled" ρ.** These values are development estimates with their own SE (about 0.016 to 0.02), used as planning values, not as truths.
- **Cost of a larger M or n_test.** Not measured (D-C, D-D).

## 10. Reproduction

Directory: `docs/agent/notes/2026-10-21-math-interval-quality-proposals/`. Run from the directory, with `JAX_PLATFORMS=cpu OMP_NUM_THREADS=4` and `/home/brianm/projects/physics/chaos/lpcstudy/.venv/bin/python`. `common.py` imports the analysis helpers of the DEV-2 code tree (`run/r1-c9bb981`) read-only.

| script | what it does | randomness | output |
| --- | --- | --- | --- |
| `s1_reproduce.py <DEV-2 run> <code>` | bitwise reproduction | run seed | — |
| `s2_widths.py` | widths, SEs, block sweep, scaling, attenuation | `make_rng(20261021, "wu0032", ...)`, `"wu0032-sub"` | `s2.log`, `s2_widths.json` |
| `s3_seeds.py [ids]` | between seeds, pooled | — | `s3.log`, `s3_freeze1.log` |
| `s4_power.py` | power, required n, group-sequential | `"wu0032-gs"`, `"wu0032-gs-power"` | `s4.log` |
| `s5_decision_estimand.py` | G | `"wu0032-s5"` | `s5.log` |
| `s6_simulation.py 10000` | size and power by simulation, synthetic C7 design | `"wu0032-s6"` | `s6.log` |
| `s7_h3c.py`, `s7b_tail.py` | H3c tails and Rao–Blackwell version | `"wu0032-s7"` | `s7.log`, `s7b.log` |
| `s8_other_primaries.py` | sealed-interval arithmetic, H2b and H3c planning | — | `s8.log` |
| `s9_attenuation.py` | attenuation from the halves | `"wu0032-s9"` | `s9.log` |
