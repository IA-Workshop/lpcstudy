# Runs for the science fair and the website: rules

Written 2027-01-01, before any value of DEV-23 to DEV-27 was computed. `tools/fair_runs.py` does the runs, and `tools/fair_results.py` applies these rules. The rules do not change after the first run.

**Status of the evidence.** These are development seeds that nobody has used before. The rules are fixed in advance, but the seeds are not sealed. So the results are fresh evidence, and not a confirmatory result. Do not put them beside a sealed result (CONF-1, phase J) in one table or figure.

## Runs

| Stage | Content | Seeds |
|---|---|---|
| `cautious`, `rule` | Check of the corrected naming rule, which was already planned. Kept if it is done | DEV-21, DEV-22 |
| `names`, `names-long` | Names with the right equations, for both forecasts, 1 and 2.5 Lyapunov times ahead | DEV-23 to DEV-27 |
| `names-wrong`, `names-wrong-long` | Names with parameters 1% and 5% wrong (3 sign sets) and with a term of 1% and 5% missing (3 draws), same two lengths | DEV-23 to DEV-27 |
| `law` | The law for the size of the errors (G1 to G6 of the draft [methods version 4](../../study/methods_v4.md)) | DEV-23 to DEV-27 |
| `study-DEV-n` | The original study with its four conditions (H1 to H3), unchanged | DEV-23 to DEV-27 |
| `pendulum-*` | The films of a real double pendulum: forecasts and cause names of the 14 open launches | none |

Systems: Lorenz-63, Rössler and Chua. Sizes: the defaults of the tools, which are the planned sizes (1,000 states, 200 draws, 1% noise). No system that is kept for a sealed run is used.

## Which naming rule counts

The criteria of the corrected rule were fixed on 2026-12-27 (`lpcstudy/causes/caution.py`). If its check on DEV-21 and DEV-22 gives "use the correction", the corrected rule counts for wrong equations. In each other case the present rule counts. The report shows both rules. The stored arrays have the predictions of both, so the runs do not depend on the choice.

## Claims

The verdict of one system and seed is that of the tools, with a 95% interval. Nothing in them changes.

| Claim | Passes for one seed if |
|---|---|
| S1, S2 (right equations; equations forecast, copy forecast) | Names right above 75%, better than the best single name, and an answer at 25% of the moments or more |
| C1, C2 (controls) | The longer record beats another record; the names beat a random direction |
| N1 never worse | Against the two-step rule, the names lose less than 1 point and the error grows by less than 2% |
| N2 better names | The gain in right names against the two-step rule is above 0 |
| E1, E2 | As S1 with wrong equations; the right equations are blamed in less than 10% of the answers |
| G1 to G6, H1 to H3 | As in their design documents |

- **Five seeds, one system.** Pass if at least 4 of the 5 seeds pass and none fails. Fail if at least 4 fail and none passes. Otherwise inconclusive. This is the rule of version 4 for five seeds.
- **In general.** A claim holds in general if it passes on all three systems. N2 needs two of the three, as the owner decided on 2026-12-26 ("Never worse, better on two").
- **Length.** The runs at 1 Lyapunov time decide. Those at 2.5 are reported and decide nothing, as in the rules of 2026-12-25.
- **Original study.** The combined words describe these five seeds only. They do not replace or change a stored verdict.
- **Missing runs.** A seed without a finished run does not pass and does not fail. The report names each missing part.

**Expected, from seeds already used.** S1, S2, C1, C2, N1 and E2 pass. E1 is at risk at 2.5 Lyapunov times. N2 passes on Rössler, and can be inconclusive on Chua and Lorenz-63, so it may fail to hold in general.

## Pendulum

This is a repetition with the code of the repository, not a new test: the 14 launches and their results were known ([rules and results](2026-12-25-pendulum-causes.md)). K1 to K4 keep their stored answers. A count that differs from the note by more than 2% is a difference to explain before the website uses it. The seven reserved launches stay out. They were opened one time with the owner's approval, and their stored results stay as they are.

## What the website may say

- A claim that holds in general can be said in plain words, with "in our tests on three systems".
- A claim that passes on some systems is said for those systems only.
- A claim that fails or is inconclusive is said as such, or left out with its number in the details.
- Each number comes from `fair.json` or the stored arrays, through the build script of the website.
