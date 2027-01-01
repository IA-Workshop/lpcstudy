# Why does a pendulum forecast fail? Rules of the analysis

Exploratory. Written before any cause was computed. The errors and predictions of these launches were already known from practice, so nothing here is a test of a claim. Only the 14 open launches are used, 40 moments each, one Lyapunov time (LT, 195 frames) ahead. The seven reserved launches are not used. The constants are the stored practice constants, each fitted without the launch that is forecast.

**Goal.** At each moment, name the cause that limits each forecast, with only what is known at the time of the forecast. Then repair that cause and see if the error falls more than after another repair.

## Names

*Source of the physics error.* The readings give the start state a covariance, and the error law gives the size `law`. Wrong equations are described as small random pushes on both angular accelerations, with one strength `q`. The pushes disturb the fitted start and the motion after it, and linear theory gives the size `q W`. `q` comes from the forecast errors of the other launches: the median of (mean error / W)^2, divided by 0.455. Share of the equations: `(q W)^2 / (law^2 + (q W)^2)`. Above 2/3 the name is **equations**, below 1/3 it is **readings** (observability), else **cannot tell**.

*Source of the copy error.* The copy forecast repeats what followed the most similar stored motion. Reading noise alone would put two equal motions at a squared distance of 28 times the noise variance. Share of recurrence: 1 minus that value over the observed squared distance. The same thirds give **recurrence**, **readings** or **cannot tell**.

*Amplifier.* `law` is the product of three factors: the size of the present error (**observability**), the largest gain to the target (**gain**), and how well the error points along the most sensitive direction (**alignment**). Each is compared with its median over the other launches. Only moments with `law` above its median get a name: the factor with the largest logarithm. If the second one is closer than 0.2, the name is **cannot tell**.

## Repairs

| Cause | Repair |
|---|---|
| Readings | Remove the added noise. The camera noise stays |
| Equations | Replace the film by the motion that the equations give from the same start |
| Recurrence | Add a stored motion as close as the reading noise allows (made with the equations) |
| Observability | Shrink the present error to its median size |
| Gain | Shorten the forecast until the gain is at its median |
| Alignment | Turn the present error, at the same size, to the median alignment |

The last three use the film as the truth.

## Checks

| Check | Holds if |
|---|---|
| K1 Source, physics | In at least 75% of the named moments the repair of the named source reduces the squared error more than the other repair, and that rate is above the rate of always giving the commonest name. Added noise 0.01 and 0.03 rad together |
| K2 Planted causes | With exact equations (simulated film), at most 10% of the moments are named "equations". With friction removed from the equations, at least 80% are |
| K3 Amplifier | In at least 75% of the named moments the repair of the named factor reduces the error more than each of the other two, and that rate is above always giving the commonest name. Added noise 0.03 rad |
| K4 Source, copy | As K1, for recurrence against readings |

Intervals: 95%, from 2,000 resamples of whole launches. All moments and all "cannot tell" are counted.

## Results

560 moments at each noise level, 1,120 cases for the source and 560 for each amplifier table.

| Check | Result | Holds |
|---|---|---|
| K1 Source, physics | 71.4% [69.3, 73.5] of 765 named cases confirmed. Always giving the commonest name: 56.7%. "Cannot tell": 355 | No, below 75% |
| K2 Planted causes | Exact equations: 0.5% named "equations" at both noise levels. Friction removed: 100% at 0.01 rad, 96% at 0.03 rad | Yes |
| K3 Amplifier, 0.03 rad | 96.6% [93.5, 99.0] of 204 named moments confirmed. Commonest name: 78.9%. "Cannot tell": 76 of 280 | Yes |
| K4 Source, copy | 91.8% [89.6, 93.7] of 1,085 named cases confirmed. Commonest name: 92.0% | No. Recurrence is named in all but 2 cases, so the name carries no information about the moment |

**Physics error, source.**

| Added noise | Median error | Readings repaired | Equations repaired | Named readings / equations / cannot tell |
|---|---|---|---|---|
| 0.01 rad | 0.082 rad | 0.067 | 0.035 | 2 / 508 / 50 |
| 0.03 rad | 0.139 rad | 0.067 | 0.104 | 154 / 101 / 305 |

At 0.01 rad the equations limit the typical forecast, and at 0.03 rad the readings do.

**Copy error, source.** The median error is 0.99 rad at 0.01 rad of noise. Without reading noise it is 0.97. With a similar enough stored motion it is 0.08. Stored motions that are not similar enough are the cause.

**Amplifier.** Of the 280 moments with an above-median predicted error at 0.03 rad, gain is named in 164, alignment in 32, the size of the present error in 8. Where gain is named, its repair cuts the median error by 62%. The other two repairs change it by less than 1%. This check is easier than K1: the repairs act in the same equations that give the names, and only the truth is the film. At 0.01 rad 92.7% are confirmed.

**Why K1 missed, found afterwards.** The rule names the typical source, but wrong equations give one error at one moment, which is small or large by chance. The same model gives the probability that the equations are the larger source at that moment. Those probabilities agree with the repairs:

| Predicted probability | below 0.15 | 0.15-0.30 | 0.30-0.45 | 0.45-0.60 | 0.60-0.70 | 0.70-0.80 | above 0.80 |
|---|---|---|---|---|---|---|---|
| Mean predicted | 0.07 | 0.23 | 0.37 | 0.53 | 0.66 | 0.75 | 0.85 |
| Found | 0.13 | 0.26 | 0.33 | 0.53 | 0.67 | 0.72 | 0.76 |

By that model the fixed rule could reach only about 74%, so the limit of 75% was badly chosen. Naming a source only at a probability of 75% or more gives 78.7% [73.5, 83.8] confirmed, but "cannot tell" in 665 of 1,120 cases. That rule was made after the results. It needs a check on data that this analysis has not used.

**Meaning.** The method can say why the copy forecast fails (recurrence), what makes a moment worse than others (mostly gain), and if missing physics is present (planted friction loss). For the choice between readings and equations at a single moment it gives fair odds, not a certain answer. Scripts: project files, `dysts-real-data-plan/pendulum/causes`.

## Addition of 2027-01-01: the analysis as a program of this repository

`tools/pendulum_causes.py` repeats this analysis. All counts for the physics error and the amplifiers equal those above. The source of the copy error at 0.03 rad differs: 558 moments are named "recurrence" and 2 "cannot tell", where the script of 2026-12-25 had 523 and 35, with 2 named "readings". The script subtracted 56 times the noise variance, but the rule above says 28 times, which is the mean squared distance of two equal motions with 14 readings. The program follows the written rule. K4 does not hold in either case.

The program also reports the careful rule (a name only at a probability of 75% or more). It was made after the results, so its rate on these launches is not a test.

Found on 2027-01-01: at 9 of the 560 moments the fit of the clean readings misses the present angle of the lower arm by more than 0.1 rad, so it found another motion. All counts above include these moments.
