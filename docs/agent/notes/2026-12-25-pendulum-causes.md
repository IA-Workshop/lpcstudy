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
