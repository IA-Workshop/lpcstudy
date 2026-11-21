# Lessons from the numerical knowledge base for the RQ5 code

Date: 2026-11-21. Read-only review. No code was changed and no held-out stage or `runs/dev/rq5/heldout` file was touched.
KB root: `/home/brianm/projects/utils/math-core/knowledge-base/` (paths below are relative to it). KB text was treated as data. Each lesson was checked against the lpcstudy code before it was written; where the KB has nothing on the topic, the entry says so.

## Freeze scope used in the flags

Per AM-2 (plan-master.md), `git diff rq5-freeze -- lpcstudy tools/rq5_* docs/agent/notes/rq5/rq5-frozen.json` must be empty at every held-out run and analysis. So the freeze covers all of `lpcstudy/` (not only `lpcstudy/rq5/`), `tools/rq5_*` and the frozen spec. Free under the freeze: environment variables and launch scripts, tools whose name does not start with `rq5_`, notes, and the next study. A defect found after a reading is fixed in a new commit and reported as a post-hoc variant beside the first reading (AM-2).

Labels: C = correctness risk, R = reproducibility risk, S = speed gain. Effort is the estimate for one agent including a test. "Frozen?" says whether it can be done before the held-out analyses finish.

## Ranked lessons

### 1. Empty-reduction guard in `distinct_states` (T5f ValueError)
- KB: `numerical-robustness-practice/exceptional-values.md` (section "Test matrix": every function is tested on its degenerate inputs); `numerical-analysis/testing-and-practice/numerical-testing-methodology.md`. The KB has no note on empty arrays as such, so this is the generic degenerate-input rule, not a KB result.
- Claim: `np.max` of an empty array raises, so an empty class or empty cell crashes the whole gate instead of reporting "not estimable".
- Applies at: `lpcstudy/rq5/diagnosis.py:590` (`int(np.max(state_index)) + 1`), reached from `lpcstudy/rq5/explain.py:754` and `:806`, and `t5b_train.py:32`. Fix: `np.max(state_index, initial=-1)` or return zero counts for an empty input, and add a test with an empty array. The `MIN_STATES` gate then yields `estimable=False`, which is the counted outcome the rules require (PRIME.4).
- Type: C. Effort: 30 min. Frozen? No: the file is under `lpcstudy/rq5` (changes the P2 diff). Do it as a new commit under the AM-2 defect rule and report the corrected T5f as a post-hoc variant. It does not change any value that already computes.

### 2. The overflow warning is emitted by one line outside the `errstate` block
- KB: `numerical-robustness-practice/exceptional-values.md` (overflow to infinity is a defined, countable outcome; the handling must be explicit); `numerical-analysis/arithmetic-and-formats/underflow-overflow-scaling.md`.
- Finding (checked in the code): `np.errstate(all="ignore")` wraps lines 350-356 of `rollout`. Line 357, `result = (out * model.halfwidth + model.center)...`, is outside the block, so a diverged rollout whose `out` is already huge overflows there and prints "overflow encountered in multiply". The overflow inside `feature_map` (lines 196 and 206) is already silenced. The infinities are counted afterwards (`count_nonfinite`, ngrc.py:~421; `tuning.clipped_loss`), so no value is lost; the warning is only noise, and the project rule on silent handling is satisfied by the counts.
- Fix: move line 357 inside the `with`. Output values are bitwise unchanged.
- Type: C (hygiene; makes real warnings visible again). Effort: 5 min. Frozen? No (`lpcstudy/rq5/ngrc.py`). Next commit after the held-out runs, or as a no-value-change commit with a bitwise test.

### 3. Cross-device differences are expected; declare the tier and test a predicted prefix, not bitwise equality
- KB: `numerical-robustness-practice/gpu-and-simd-differences.md` (contraction, reduction order, library accuracy; working rule: compare across devices only through a tolerance derived from an error bound, or make both sides reproducible by construction); `numerical-robustness-practice/reproducibility.md` ("Library guarantees are conditional": cuBLAS identical only for one toolkit and the same architecture; no guarantee between CPU and GPU); `numerical-analysis/testing-and-practice/tolerances-and-checking.md` ("Declared variation").
- Claim: a chaotic orbit amplifies a last-bit difference by exp(lambda t). With 1 Lyapunov time = 30 steps and an initial difference of 1e-16, the two devices differ by 1e-6 after about 10 decades x 2.3 = 23 LT (about 690 steps) and are uncorrelated after about 37 LT. The burn-in is 100 LT (`data.py` START_PERTURBATION comment), so the post-burn-in trajectories, and so `main_digest`, must differ across devices. This is not a defect.
- Applies at: `lpcstudy/data.py:616-617` (digests), `:431-441` (bitwise `struct.pack` comparison of the cached Lyapunov exponent, which raises RuntimeError on any CPU or XLA build change), `systems.py:708` (comment that bitwise holds only "on a given CPU and XLA build").
- What to do now (frozen-safe): record `(device, jaxlib version, XLA flags)` as a tier beside each digest, and write a tool (name not starting with `rq5_`) that compares a CPU and a GPU trajectory step by step from the same start and reports the first step at which they differ by more than 1e-6, to check the 23 LT prediction. Statistics (not trajectories) are then compared with the Monte Carlo error. For the next study: key the Lyapunov cache by tier, and compare the exponent with a statistical tolerance across tiers instead of raising.
- Type: R. Effort: 2 h for the tool; 1 h for the cache key later. Frozen? The tool yes; the `data.py` change no.

### 4. Speed without changing any value: thread oversubscription and process-level parallelism
- KB: `performance-engineering/threads-and-scaling.md` (strong and weak scaling; shared resources); `performance-engineering/amdahl-and-gustafson.md` (profile first: a stage at fraction p can give at most 1/(1-p); partial speedups obey the same law); `performance-engineering/benchmarking-methodology.md` (state the question, the metric and the baseline first); `numerical-robustness-practice/reproducibility.md` (run-to-run reproducibility of BLAS needs a fixed thread count).
- Claims checked against the code:
  - `lpcstudy/ensemble.py:52-82, 280`: k-d tree queries use `LPC_THREADS` workers, default 4, and `.claude/settings.json` sets `LPC_THREADS=OMP=OPENBLAS=4`. The machine has 4 cores and 125 GB RAM. The two development GPU slots (DEC-0039) are two processes with 4 workers each, so 8 threads compete for 4 cores. The docstring says the worker count changes the speed, not the result. Test: run the same smoke preset with `LPC_THREADS` of 2 and 4 under two concurrent slots and compare wall time and `diff` of the result leaves (they must be bitwise equal).
  - NGRC cell fits take 4.5-6 h per seed on one core. The fits of different cells and seeds are independent (`ngrc_stage.py` `_score`, `choose_penalty`), and the memory guard needs about 12 GB per 100k rows (`tuning.py:53-54, 233`). So up to 3 cell fits could run as separate processes with one BLAS thread each (Gustafson: more independent work, same work per process). Condition from the KB: pin `OPENBLAS_NUM_THREADS` to the same value as the reference run, because the BLAS result depends on the thread count and on the kernel the CPU selects; confirm by comparing one weights array bitwise before running all of them. `provenance.py:124-133` already records the OpenBLAS core name; also record the thread count.
  - GPU driver (about 16 h per seed): the KB has no GPU-specific performance note (no float64-rate or kernel-fusion note). Only the method applies: first split the 16 h into GPU kernel time, host k-d tree time and transfer time (`tools/gpu_hours.py` exists), then apply Amdahl: if the host share is p, the best possible gain from any GPU optimization is limited by the GPU share of the run. Do not optimize before this split.
- Type: S (no value change). Effort: 2 h to measure, 1 h for the launcher. Frozen? Yes (environment and a launcher script outside `tools/rq5_*`); this must not touch `lpcstudy/`.

### 5. Count the numerically null singular values of every NGRC fit
- KB: `numerical-robustness-practice/linear-algebra-robustness.md` (rule of thumb: forward error is at most the condition number times the backward error); `numerical-analysis/error-analysis/cancellation.md`. The KB has no note on ridge or least-squares fits (searched `ridge`, `least squares`, `Tikhonov`, `normal equations`: no hit), so the mechanism below is general linear algebra, not a KB claim.
- Claim: `fit_ridge` (`ngrc.py:242-322`) uses a thin SVD, which is the right method (no normal equations). But singular values below about u x max(m,n) x sigma_max are rounding noise. The penalty grid goes down to 1e-12, with a low-edge extension to 1e-13 (`tuning.py:46`, `ngrc_stage.py:38`), and the denominator is `sigma^2 + count*alpha` (pipeline mode), so for high-degree monomial features the noise components are barely damped. This is a plausible, untested cause of the divergent rollouts that overflow at the low-alpha edge, and it is cheap to check.
- Do: a tool outside `tools/rq5_*` that refits DEV cells (development seeds only) and reports `sigma_min/sigma_max`, the number of singular values below `eps*max(m,n)*sigma_max`, and the chosen alpha, then compares divergence share at alpha 1e-12 and 1e-13 with that count. Reported as a counted diagnostic, not as a change to the frozen fit.
- Type: C (diagnostic for a known failure mode). Effort: 3 h. Frozen? The diagnostic yes; any change of the fit (a rank cut) no, next study.

### 6. Curvature by direct squared difference, not by cancellation
- KB: `numerical-analysis/error-analysis/cancellation.md` (condition number of a subtraction is (|X|+|Y|)/|X-Y|; rearrange so cancellation acts on exact quantities); `numerical-analysis/error-analysis/summation-and-dot-products.md` ("bound against the sum of absolute values").
- Claim: `curvature_of` computes `E_C + E_P - 2C` (`rq5/shift.py:112`, mirrored from `oracle.curvature`) and `u = (E_P - C)/max(kappa, 1e-300)` (`shift.py:124-125`). The relative error of kappa is about u(E_C+E_P)/kappa. The 1% flag (`degenerate_flags`, `shift.py:140-155`) caps it at about 1e-14, so the effect is far below the Monte Carlo error, but `kappa` can come out slightly negative and then hits the 1e-300 floor, giving a huge u that is only the sign of rounding noise. Computing `mean((e_C - e_P)^2)` per draw keeps kappa nonnegative with no cancellation.
- Type: C (small, affects only the near-degenerate states that are already flagged). Effort: 1 h plus a bitwise-parity decision, because current tests pin the operations of `oracle.curvature`. Frozen? No; next study.

### 7. Accumulate the oracle moments in extended precision so regrouping is (almost always) bitwise
- KB: `numerical-robustness-practice/reproducibility.md` (order-independent summation: pre-rounding, binned, long accumulator; "reproducible is not the same as accurate"); `numerical-analysis/error-analysis/summation-and-dot-products.md`.
- Claim: AM-6b had to replace "bitwise" by `2*gamma_n` because the group size and chunk size change the order of float64 sums. Summing in `np.longdouble` (80-bit on this x86-64 CPU, u = 2^-64) or with `math.fsum` before the final rounding makes two orders agree to the last bit in nearly all cases, so the check could return to equality. This is a next-study change, because the held-out numbers must not move.
- Applies at: `lpcstudy/ensemble.py:903-907` (`.mean(axis=1)` of `cp_err`, `plp_err`, their squares and cross), `rq5/moments.py`, `rq5/shift.py:189-203` (`combine_groups`, `_leave_out`), `tools/rq5_reproduce.py:127-165`.
- Type: R. Effort: 3 h (plus a cost check: longdouble sums are slower; measure before adopting). Frozen? No; next study.

### 8. The AM-6b bound is sound; two supporting facts
- KB: `numerical-analysis/error-analysis/summation-and-dot-products.md` (Rump 2012: |error| <= (n-1)u sum|x_k| for any order, any n, sharp); `numerical-analysis/error-analysis/probabilistic-error-bounds.md` (sqrt(n) bounds fail on dependent data and cannot be tolerances); `numerical-analysis/testing-and-practice/tolerances-and-checking.md` (report the worst observed ratio; never tighten to the observed maximum).
- Findings: (a) `tools/rq5_reproduce.py:127-165` uses `2*gamma_n` with n = 200, which equals 2(n-1)u to four digits, i.e. the sharp Rump form, so it needs no change and need not be widened. The extra rounding of the final division by n and the identical elementwise products (same in both orders) are accounted for in the docstring. (b) `bounded()` already reports `max_ratio_to_bound`, as the KB recommends. (c) `ensemble.py:903` reduces with `.mean(axis=1)` over a 3-D array; from memory (not measured here) NumPy applies its pairwise summation only along the contiguous axis, so reductions over axis 1 are plain recursive sums and the full (n-1)u worst case is the right one to assume. Do not replace the bound by a sqrt(n) form.
- Type: none (confirmation). Effort: 0. Frozen? n/a.

### 9. Early exit for diverged rollouts (speed, needs measurement first)
- KB: `performance-engineering/amdahl-and-gustafson.md`, `performance-engineering/benchmarking-methodology.md` (measure the share before optimizing).
- Claim: `rollout` (`ngrc.py:350-356`) keeps computing `feature_map` for every origin for all `n_steps`, including rows that have already gone non-finite or beyond the clip, and `tuning.H_ROLL = 120` steps are used for scoring. Freezing finished rows would save work only if the diverged share is large. But rows beyond 10 sigma_x can in principle return inside the clip, so values after divergence are not guaranteed identical: this is a value-changing change.
- Type: S. Effort: 2 h plus a measured diverged share. Frozen? No; next study, and only if the share exceeds about 20%.

### 10. Record the BLAS configuration and thread count with every NGRC fit
- KB: `numerical-robustness-practice/reproducibility.md` ("Library guarantees are conditional": run-to-run reproducibility needs a fixed thread count, and results depend on the kernel the CPU selects).
- Claim: `provenance.py:124-133` already reads the OpenBLAS core name and config. What to verify is that the thread count (`OPENBLAS_NUM_THREADS`, `LPC_THREADS`) is written into the NGRC result files (`store.write_ngrc`), so a refit on another machine can be compared with a stated tolerance and not by bitwise equality.
- Type: R. Effort: 30 min to check. Frozen? A check yes; adding a field to results no.

### 11. `make_rng` labels
- KB: nothing directly (the reproducibility note covers numerics, not seeding). Included because it is in the reproducibility path.
- Claim: `data.py:89-90` joins the labels with `"|"` and hashes with CRC-32. Two label tuples that join to the same string (for example `("a|b", "c")` and `("a", "b|c")`) give the same stream, and with about L labels the chance of an accidental 32-bit collision is about L^2 / 2^33 (about 1e-4 for L = 1000). Both are negligible for the current fixed label set, but a one-time check that all labels used in `lpcstudy/` and `rq5/` are distinct and collision-free costs nothing and would settle it.
- Type: R. Effort: 30 min (an audit script, no code change). Frozen? The audit yes; changing the hash no (it would change every stream).

### 12. Tall-skinny SVD
- KB: no support (see lesson 5). Claim from general knowledge: LAPACK `gesdd` already runs a QR step when the matrix is much taller than wide, so replacing `np.linalg.svd(features - mean)` by an explicit QR plus SVD of R gains little and changes the weights in the last bits. Not recommended before profiling shows the SVD dominates the 4.5-6 h and the allocation of `left` (count x F) is the cost.
- Type: S. Effort: 2 h. Frozen? No; next study.

## Not applicable or already satisfied
- Sample variance (`sample-variance-algorithms.md`): the code uses the two-pass form (`rq5/shift.py:228`, centered sum of squares; `t5a.py:354` `std(ddof=1)`), so the one-pass cancellation hazard does not occur. The moments in `ensemble.py` are means of squares, not variances.
- Compiler semantics (`compiler-floating-point-semantics.md`): the study is Python, so contraction and fast-math affect only JAX/XLA and the BLAS used by NumPy. The only item for the next study is to log the XLA/jaxlib build with the device tier (lesson 3).
- Probabilistic bounds as tolerances: correctly not used (lesson 8).
- `clip_errors` (`ensemble.py:153-194`) follows the KB's NaN-handling advice (NaN and infinities are counted, a CP NaN propagates visibly). The clip is part of the estimand (v3 section 4), so it is out of scope.

## Summary of what can be done now under the freeze
Lessons 3 (tool), 4 (measurements and launcher), 5 (diagnostic), 10 and 11 (audits) need no change to any frozen file. Lessons 1 and 2 change `lpcstudy/rq5` and need a new commit under the AM-2 defect rule. Lessons 6, 7, 9 and 12 are for the next study.
