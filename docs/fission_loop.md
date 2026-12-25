# A coolant loop that fission heats

<!-- techlint: ste flavored -->

This page derives an exploratory test system for the method: a ring of fluid that a small reactor core heats from below. The code is `lpcstudy/screens/fission_loop.py`. No study run can select this system, and its numbers are not study results.

The system is useful for two reasons. Without the reactor physics, it is the Lorenz-63 system with one parameter changed. With it, a forecaster can leave out a real physical effect, the temperature feedback, and we can ask if the method finds the fault.

The model was derived for this project. It has not been compared with an experiment.

## The physics

A vertical ring holds the fluid. The angle $\varphi$ starts at the bottom and increases in the direction of positive flow. The core heats the fluid most at the bottom and not at all at the top. Warm fluid on one side is lighter, so it rises and turns the ring. This is *natural circulation*: no pump is necessary.

Time is in units of the *heat-loss time*, in which the fluid loses its heat to the surroundings. Temperatures are above the surroundings, in scaled units. The fluid temperature $T(\varphi, t)$ and the flow speed $x(t)$ follow

$$\frac{\partial T}{\partial t} = -x \frac{\partial T}{\partial \varphi} + r P \, (1 + \cos\varphi) - T, \qquad \frac{dx}{dt} = \sigma \, (y - x),$$

where:

- $r$ is the *heating number*, the strength of the heating at steady power.
- $P(t)$ is the fission power, as a fraction of the steady power.
- $\sigma$ is the *friction number*, the friction rate over the heat-loss rate.
- $y$ is the sideways part of the temperature. It drives the flow.

Write the temperature as $T = h + c \cos\varphi + y \sin\varphi$. Here $h$ is the mean temperature and $c$ is the difference between the bottom and the top. The heat equation then gives three exact equations, because the other harmonics decay and do not act on the flow:

$$\frac{dy}{dt} = x c - y, \qquad \frac{dc}{dt} = r P - c - x y, \qquad \frac{dh}{dt} = r P - h.$$

If $P = 1$ always, then $(x, y, r - c)$ follows the Lorenz-63 equations with $\beta = 1$.

## The reactor

Most neutrons of fission appear at once. A small part, the *delayed neutrons*, comes seconds later from *precursors*, fission products that decay. The *reactivity* $\rho$ measures how far the chain reaction is from balance. In the unit *dollar*, the reaction needs no delayed neutrons at $\rho = 1$.

A hot core has a lower reactivity. This *negative temperature feedback* is

$$\rho = -a \left( h + \tfrac{1}{2} c - r - \tfrac{1}{2} \right),$$

where $a$ is the feedback strength (dollars per unit of temperature). The *core temperature* $h + c/2$ is the mean of $T$ with the weight $1 + \cos\varphi$ of the heat source. In steady flow, $c = 1$ and $h = r$, so $\rho = 0$ and $P = 1$.

The prompt neutrons react in milliseconds, much faster than the flow. The *prompt-jump approximation* treats this reaction as instantaneous. With one group of precursors $d$ and their decay constant $\lambda$, it gives

$$P = \frac{d}{1 - \rho}, \qquad \frac{dd}{dt} = \lambda \, (P - d).$$

The approximation needs $\rho < 1$. The core temperature cannot be negative, so $\rho < 1$ always holds if $a < 1 / (r + 1/2) = 0.035$.

## The parameters

| Parameter | Key in the code | Value | Reason |
|---|---|---|---|
| $\sigma$ | `sigma` | 10 | The Lorenz-63 value |
| $r$ | `heating` | 28 | The Lorenz-63 value |
| $\lambda$ | `decay` | 4.8 | 0.08 per second times an assumed heat-loss time of 60 s |
| $a$ | `feedback` | 0.02 | 0.57 dollars from a core at the temperature of the surroundings to steady flow |

With these values, the largest Lyapunov exponent is 0.53 per heat-loss time, and the Kaplan-Yorke dimension is 2.78. The flow reverses at irregular times.

The feedback strength decides the behavior. In a separate exploratory program, 64 of 64 starts stayed chaotic for 1000 time units at $a = 0.01$ and at $a = 0.02$. At $a = 0.03$, 6 of 64 starts were in nearly steady flow. At $a = 0$, 16 of 64 starts were in a second state with an exponent below 0.1. Thus use $a$ from 0.01 to 0.02.

## The assumptions

- The flow has one speed around the ring, and the friction is linear.
- The fluid loses heat at the same rate everywhere. A real loop has a cooler near the top.
- The fuel has the temperature of the fluid. Real fuel is hotter, and it reacts later.
- One group replaces the six groups of precursors. Xenon and decay heat are left out.

## A forecaster without the feedback

To leave out the reactor physics, set `feedback` to 0 and start with $d = 1$. The power then stays at its steady value. The forecaster uses the equations of a loop with a constant heater, while the truth has a core that responds to its temperature.

## Glossary

| Term or symbol | Definition |
|---|---|
| $a$ | Feedback strength (dollars per unit of temperature) |
| $c$ | Vertical part of the temperature, from the bottom to the top |
| $d$ | Precursors, as a fraction of their steady amount |
| delayed neutrons | Neutrons that precursors emit seconds after fission |
| dollar | Unit of reactivity. At 1 dollar, the chain reaction needs no delayed neutrons |
| $h$ | Mean temperature of the loop |
| heat-loss time | Unit of time of the model |
| $\lambda$ | Decay constant of the precursors (per heat-loss time) |
| $P$ | Fission power, as a fraction of the steady power |
| $r$ | Heating number |
| $\rho$ | Reactivity (dollars). On the other pages, $\rho$ is the noise level |
| $\sigma$ | Friction number |
| $\varphi$ | Angle from the bottom of the ring |
| $x$ | Flow speed, the observed variable |
| $y$ | Sideways part of the temperature |
