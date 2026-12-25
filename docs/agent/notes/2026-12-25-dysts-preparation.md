# Preparation for the tests on dysts and on a real circuit

Development work of 2026-12-25. It prepares two later tests of the error law of [methods version 4](../../study/methods_v4.md). The plan for them waits for the owner. Rules N1 to N5 and the reserved recordings were committed before the full check ran and before any recording was plotted or fitted.

**What this work does not do.** It computes no condition of predictability and no forecast error for a `dysts` system. It does not run `Lorenz84` or `Thomas`, which share their equations with the unseen systems of version 4. It changes no file that the version 4 run imports.

## Part 1: dysts

Version 1.0 of [`dysts`](https://pypi.org/project/dysts/) has 222 continuous systems. `lpcstudy/survey/collection.py` leaves out a system by its labels: the equations are already in the study, an outside force, a Hamiltonian, a coordinate that grows without limit, more than five state variables, no positive exponent, or conserved volume. 151 systems remain.

`tools/survey_check.py` then measures each one on the CPU. One Lyapunov time (LT) is 30 steps, from our own exponent. A system is *usable* if all five rules hold:

| Rule | Limit | Reason |
|---|---|---|
| N1 step | Error of one step at most 1e-4 standard deviations, with at most 200 RK4 substeps | The nine development systems of the study have 1e-6 to 9.4e-5, with 4 to 62 substeps. The reading noise is 1e-2 |
| N2 orbit | 500,000 steps stay finite. In the last tenth, no mean moves by more than 0.2 standard deviations, and no standard deviation changes by more than 20% | Version 4 needs an orbit of this length for the state estimator. A system can leave the chaotic set late |
| N3 chaos | The largest exponent is positive, with a standard error of at most 5% | It sets the time unit |
| N4 flow | One other exponent is within 10% of the largest from zero | An autonomous flow on a bounded orbit has a zero exponent. A miss shows an estimate that did not converge |
| N5 contraction | The exponents add up to less than -1% of the largest | The method needs an attractor |

The exponents are the mean of 64 orbits of 100 LT each.

## Part 2: circuit recordings

The recordings are [Zenodo 22857591](https://zenodo.org/records/22857591) (CC BY 4.0), described in [arXiv:2610.13388](https://arxiv.org/abs/2610.13388). There are four boards. Runs 1 to 161 of a board should be the supply voltages from 2 V to 10 V in steps of 50 mV.

**Reserved for the later test.** Nobody plots, fits or measures these before the rules of that test are fixed:

- all of board 4;
- on boards 1 to 3, the runs that `lpcstudy/survey/circuit_split.py` lists: a random third of the 161 run numbers, the same on each board.
