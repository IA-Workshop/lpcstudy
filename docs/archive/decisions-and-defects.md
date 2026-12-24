# Decisions and defects in plain words

<!-- techlint: ste flavored -->
<!-- techlint: glossary glossary.md -->

This guide lists every recorded decision (`DEC-nnnn`) and defect (`DEF-nnnn`) of the study, with one plain sentence for each. The full text stays in [docs/agent/records/decisions.md](../agent/records/decisions.md) and [docs/agent/records/defects.md](../agent/records/defects.md), because code comments and tests refer to it. Where this guide and those files differ, those files are correct. Terms are defined at first use and in the [Glossary of terms](glossary.md#glossary-of-terms) and the [Glossary of symbols](glossary.md#glossary-of-symbols).

## The decisions that matter most

**How a verdict is made (DEC-0008, owner rulings of 2026-10-11).** Each hypothesis has a *band*, the range of values that supports it. A *confidence interval* is a range that contains the true value in a stated share of repeated studies. The interval is compared with the band:

- Interval completely inside the band: **pass**.
- Interval completely outside the band: **fail**.
- Anything else: **inconclusive**.

A statistic on a subset needs at least 50 states. With fewer states, the verdict is inconclusive. This rule prevents a strong claim from weak data.

**How the three systems are combined (DEC-0016, overall verdict).** A hypothesis is "supported" only if it passes on Lorenz-63, Rössler and Chua. It is "not supported" if one system fails. In all other cases it is inconclusive.

**Keep the sample size (DEC-0029, full preset for the sealed run).** The rehearsal showed that one hypothesis could reach a pass only on Chua. The owner kept the planned size, and stated the limit.

**One official device (DEC-0031, sealed run on the CPU).** CPU and GPU runs of one seed can differ. The team chose the official device before the run, so that nobody could select the better result later.

**Keep the intervals as planned (DEC-0032, freeze-blocker rulings).** The intervals contain the true value slightly less often than their stated level. The team knew this before the sealed run. It kept the planned method and reported the limit, because a new method needs its own checks.

**Accept a weak test as a limitation (DEC-0041, power of H2a(ii)).** One part of hypothesis H2a can fail, but it can almost never pass at this sample size. The owner accepted this and did not change the rule after the result was known.

## Register of decisions

The column "Settled by" has these values:

- **Owner**: the owner decided it directly.
- **Ratified**: an agent proposed it, and the owner approved it with DEC-0026 (ratification of all recommendations).
- **Agent**: the main agent decided it under a general instruction of the owner.

| ID | Decision | What it means | Settled by |
|---|---|---|---|
| DEC-0001 | Separate development and confirmatory seeds | Exploration uses listed seeds. The final seed is secret until the run, and its digest is published first | Owner, with the rules of 2026-10-10 |
| DEC-0002 | Wording of the test-tier checks | Four checks were reworded so that the tools could run them. None became easier | Ratified |
| DEC-0003 | Rules of the test-selection tool | The tool follows the written rules, and never selects fewer tests than they ask | Ratified |
| DEC-0004 | Plan of the seed and provenance unit | Answers to eight planning questions. No number changed | Ratified |
| DEC-0005 | Plan of the run scripts | Long CPU runs take the same lock as GPU runs, so only one runs at a time | Ratified |
| DEC-0006 | Tolerance of the memory test | The limit comes from how the operating system counts memory, not from trial and error | Ratified |
| DEC-0007 | Removal of old experiments | Which removed items were done earlier than planned | Ratified |
| DEC-0008 | Owner rulings of 2026-10-11 | The verdict rule, the 50-state minimum, and how to fix the open defects | Owner |
| DEC-0009 | Page limit for web research removed | The researcher agent could read more pages. The other limits stayed | Owner |
| DEC-0010 | Use of three literature searches | No published exponent exists for the Chua parameters of the study, so this is a stated limitation | Ratified |
| DEC-0011 | Statistics of the H2 and H3 hypotheses | The 50-state minimum does not apply to each regime in the survival test. Sorting must be stable | Ratified |
| DEC-0012 | One shared set of interval and verdict functions | Three groups of tasks use the same code. A failed resample counts against the claim | Ratified |
| DEC-0013 | Horizon of the rule for the number of regimes | The rule is evaluated at 1 Lyapunov time | Ratified |
| DEC-0014 | 50-state minimum for the estimate Q-N | The same minimum applies to this estimate | Ratified |
| DEC-0015 | Check V7 at the smallest size | V7 tests the program, not a hypothesis. It does not have to pass in the short smoke run | Owner |
| DEC-0016 | Overall verdict | "Supported" needs a pass on all three systems | Ratified |
| DEC-0017 | Counting of replaced values | First count, change nothing. A diverging orbit stops the run | Ratified |
| DEC-0018 | Meaning of the coverage simulations | Low coverage is a property of the method. The simulations record it, and they fail only if the code differs from the prediction | Ratified (option C) |
| DEC-0019 | Criterion for the comparison with the first pilot | How to judge differences from a run on another computer | Owner |
| DEC-0020 | Reading of that criterion | Four details, each read in the stricter way | Ratified |
| DEC-0021 | Contents of the uncertainty budget | The report lists each source of error, including the interval method | Ratified |
| DEC-0022 | New baseline on the local computer | The old computer was not available, so the first version ran again locally | Owner |
| DEC-0023 | Platform record | Each output records the processor and the linear-algebra library | Ratified |
| DEC-0024 | Design of the uncertainty budget | How each row of the budget is calculated. Three later additions correct the wording | Ratified, additions by the owner |
| DEC-0025 | Diagnostics of the state estimator | Each run reports how well the least-squares fit converged | Ratified |
| DEC-0026 | Ratification of all recommendations | The owner approved every written recommendation of that date | Owner |
| DEC-0027 | Comparison of runs with new start states | The two runs are treated equally in the comparison | Owner |
| DEC-0028 | Reproducibility tolerance | What "the same result" means for each pair of devices | Owner |
| DEC-0029 | Sample size of the sealed run | The full preset, with no change | Owner |
| DEC-0030 | Rulings on the rehearsal and its tools | How the comparison tools read each kind of number | Owner |
| DEC-0031 | Sealed run on the CPU | The GPU run only informs | Owner |
| DEC-0032 | Rulings on the freeze blockers | Keep the interval method and the survival test, and state their limits | Owner |
| DEC-0033 | Rulings on the freeze audit | Four audit findings answered. Exact agreement at full size was assumed from smaller runs | Owner |
| DEC-0034 | Compute limits lifted for production runs | The limits were for development only | Owner |
| DEC-0035 | Order of entries and the second actor | The owner may do the repeat run | Owner |
| DEC-0036 | Two review findings on the report | The report shows both readings of Q-N | Owner |
| DEC-0037 | Extension program | More systems and seeds, for exploration only | Owner |
| DEC-0038 | Verdicts for the extension systems | Words for each system, and no overall verdict | Owner |
| DEC-0039 | Lorenz-96 and two GPU slots | S6 is allowed, and two development runs can share the GPU | Owner |
| DEC-0040 | Rulings after the audit of CONF-1 | Includes the corrected test of the gain bound (option C), and a simpler tool for ledger entries | Owner |
| DEC-0041 | Power of H2a(ii) | Accepted as a known limitation | Owner |
| DEC-0042 | Owner entries on audit items | The owner did not review the code. The report says so | Owner |
| DEC-0043 | Figures of the promoted report | Three figures were drawn again with the promoted title. The data are the same | Owner |
| DEC-0044 | Promotion of CONF-1 | The run became an official result | Owner |
| DEC-0045 | Separate appendix for development results | Development numbers are in their own document, apart from the sealed result | Agent |

Later decisions are in the ledger only (entries 41 to 75).

## What the defects teach

The 35 defects fall into six groups. The groups are more useful than the list.

1. **Silent corrections.** The code replaced bad values without a message. The fix was to count each one, and to stop when an orbit diverges. Cases: DEF-0001 (Silent handling of bad values), DEF-0015 (Diverging orbit gives a plausible number), DEF-0019 (Lost resamples in H2b(i)).
2. **A formula that is almost right.** Two formulas for the blend were correct only when the best weight was between 0 and 1. Test a formula also at its limits. Cases: DEF-0002 (Excess error with a clipped weight), DEF-0003 (Regime weight).
3. **Randomness that is not random.** Some parts used a fixed seed, and the start states ignored the seed. Then two "independent" runs are not independent. Cases: DEF-0011 (Fixed seed in the dimension estimate), DEF-0017 (Start states ignored the seed).
4. **Tests that cannot answer.** Some criteria could almost never pass, or failed by construction. Simulate a test on data with a known answer before you trust it. Cases: DEF-0021 (A simulation criterion fails by construction), DEF-0022 (H2a(ii) can almost never pass).
5. **Results that depend on the computer.** The number of threads, the processor and the GPU each changed the last digits, and chaos amplified them. Cases: DEF-0023 (Results depend on the number of threads), DEF-0024 (Results depend on the processor), DEF-0032 (Chua exponent varies on the GPU), DEF-0033 (State estimator varies on the GPU), DEF-0035 (Network training varies on the GPU).
6. **Checks that fail for a good program.** Two validation checks each fail on about 5% of the seeds for Chua. Before a sealed run, decide what a failed check means. Cases: DEF-0026 (V6 fails on about 4.4% of Chua seeds), DEF-0031 (V1 fails on about 5% of Chua seeds).

## Register of defects

The status words are these:

- **Resolved**: the fix is in the code, or the owner closed the defect.
- **Accepted**: the defect stays, and it is reported as a limitation.
- **Open**: the register has no final ruling.

The register in `defects.md` is not in strict date order, and some status lines are below another defect. This table gives the last state found there on 2026-12-24.

| ID | Title | Plain explanation | Status |
|---|---|---|---|
| DEF-0001 | Silent handling of bad values | Replaced and clipped values were not counted. They are counted now | Resolved. The remaining points are stated limitations |
| DEF-0002 | Excess error with a clipped weight | The formula gave too small an error when the best weight was outside 0 to 1 | Resolved |
| DEF-0003 | Regime weight | The code averaged the best weights. It must minimize the total error of the regime | Resolved |
| DEF-0004 | Missing intervals | Two tested statistics had no confidence interval | Resolved |
| DEF-0005 | Old names of the hypotheses | The code used the names of older design versions | Resolved |
| DEF-0006 | No provenance in the outputs | A result did not say which seed and code made it | Resolved |
| DEF-0007 | Tests without a checked reference | An audit found one defective test in 14 | Resolved |
| DEF-0008 | Estimate of noise sensitivity is biased | The estimate adds noise to data that is already noisy | Accepted |
| DEF-0009 | Effect of the spacing of states on the intervals | Nobody checked whether twice the spacing gives the same intervals | Accepted, not checked |
| DEF-0010 | Large seeds stop a library | scikit-learn accepts seeds only below 2³² | Resolved |
| DEF-0011 | Fixed seed in the dimension estimate | One random choice was the same in each run | Resolved |
| DEF-0012 | Search used all processor cores | It ignored the thread limit | Resolved |
| DEF-0013 | Unstable sorting | Equal values came in an order that depends on the processor | Resolved |
| DEF-0014 | V7 fails at the smallest size | The sample is too small for this check | Resolved by ruling (DEC-0015, check V7 at the smallest size) |
| DEF-0015 | Diverging orbit gives a plausible number | The Lyapunov exponent looked normal although the orbit went to infinity | Resolved: such an orbit stops the run |
| DEF-0016 | Test selection missed some tests | A test that imports a changed module was not selected | Resolved, with one known gap |
| DEF-0017 | Start states ignored the seed | All runs shared one trajectory | Resolved |
| DEF-0018 | Extreme values in the survival test | One event in a very small group can give a very small p-value | Accepted |
| DEF-0019 | Lost resamples in H2b(i) | Failed resamples were dropped without a count | Resolved |
| DEF-0020 | Intervals are slightly too narrow | They contain the true value a little less often than stated | Accepted |
| DEF-0021 | A simulation criterion fails by construction | It expected a gain of zero, but the fitted models have a small negative gain | Resolved by ruling: the value is reported only |
| DEF-0022 | H2a(ii) can almost never pass | The interval is about as wide as the band | Accepted (DEC-0041, power of H2a(ii)) |
| DEF-0023 | Results depend on the number of threads | The last digit changes | Accepted: the thread count is part of the frozen settings |
| DEF-0024 | Results depend on the processor | The linear-algebra library selects different code on different processors | Accepted: each output records the platform |
| DEF-0025 | Embedding with too few dimensions | A quality measure has no meaning when data and unknowns are equal in number | Resolved |
| DEF-0026 | V6 fails on about 4.4% of Chua seeds | A few states cross a corner of the circuit law, where the integrator loses accuracy | Accepted risk: no limit was changed |
| DEF-0027 | Only 15 iterations in the state estimator | The remaining error is not negligible in several quantities | Accepted: reported for each part |
| DEF-0028 | Order of the rules in an analysis tool | The tool applied two rules in the wrong order | Resolved |
| DEF-0029 | Unreliable test helper | A process could end while the test was looking at it | Resolved |
| DEF-0030 | Wrong statement in a comment | A lower limit in a docstring needs an extra condition. No number uses it | Accepted |
| DEF-0031 | V1 fails on about 5% of Chua seeds | The check compares slopes on two sides of a corner. The derivative in the code is correct | Open |
| DEF-0032 | Chua exponent varies on the GPU | One unit in the last digit changes the whole orbit | Open: phase J used a stored value as a workaround |
| DEF-0033 | State estimator varies on the GPU | Differences of about one part in 10⁹ on a few values | Accepted |
| DEF-0034 | Analysis tools refuse some folder names | Any path with the word "confirmatory" was refused, also for the permitted analysis | Accepted: the tools ran from another folder |
| DEF-0035 | Network training varies on the GPU | One of five repeat runs trained to different weights. No verdict changed | Accepted |

An *incident* was a defect that reached a published result. No incident was recorded.
