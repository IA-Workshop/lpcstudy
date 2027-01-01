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

**Trials before the rules were fixed.** To write the check, it was tried on five `dysts` systems: `Lorenz`, `Rossler`, `SprottB`, `Colpitts` and `DengLoladze` (which did not finish). The limit of N1 was 1e-6 at first. The study's own nine systems do not all meet that, so it became 1e-4 after the trials and before the full check.

### Result

**136 of the 151 systems are usable.** The other 15 break these rules (a system can break more than one):

| System | Broken rules |
|---|---|
| BelousovZhabotinsky, DequanLi, KawczynskiStrizhak, Tsucs2 | N1 to N5: the orbit does not stay finite with 200 substeps |
| ConsecutiveReactionCSTR, GaspardNicolis, HyperLu, MarhlCalcium | N2: the orbit does not stay finite. The other rules were not measured |
| AzizAlaouiLeslieGower, PanXuZhou | N2, N3, N4: the orbit leaves the chaotic set |
| Bouali | N2: the orbit drifts |
| LiuChen | N3, N4 |
| DoubleScrollJerk | N1, N4 |
| Sakarya | N1, N3, N4 |
| SprottMore | N1, N2, N4 |

No rule was changed after the full check. A usable system needs 8 substeps in the median, 22 on average and 128 at most. The study's own nine systems need 4 to 62.

## Part 2: circuit recordings

The recordings are [Zenodo 22857591](https://zenodo.org/records/22857591) (CC BY 4.0), described in [arXiv:2610.13388](https://arxiv.org/abs/2610.13388). There are four boards. Runs 1 to 161 of a board should be the supply voltages from 2 V to 10 V in steps of 50 mV.

**Reserved for the later test.** Nobody plots, fits or measures these before the rules of that test are fixed:

- all of board 4;
- on boards 1 to 3, the runs that `lpcstudy/survey/circuit_split.py` lists: a random third of the 161 run numbers, the same on each board.

Two exceptions happened before the split was drawn. The first lines of run 100 of board 1, which the split then reserved, were read to learn the file format. The other values of that file were only counted.

## Part 3: a simulated copy of the circuit

**Paused, no result.** The owner chose the double pendulum as the first real system before these runs finished. They were stopped and gave no verdict.

`tools/circuit_twin.py` tests the diagnosis of [the long-window method](2026-12-24-long-window-method.md) where the answer is known. The truth is the published model with the component values of board 1 at 7.00 V. Only the voltage `u1` is observed, with 1% noise. Each case has one right verdict, fixed before the runs:

| Case | Truth | Believed equations | Right verdict |
|---|---|---|---|
| exact | Published model | The same | adequate |
| parameters | Published model | Each value 5% wrong | parameters corrected |
| missing effect | Published model with 15 ohm in the base branch | Published model | cannot tell |

The size of the missing effect comes from the open recording at 7.00 V, where the base voltage rises by about 15 mV per mA. The model holds that voltage constant. The runs use DEV-0, 40 windows of 121 samples and 4,600 stored samples. With 40 windows, the misfit ratio of exact equations has a standard error of about 0.026, so the limit of 1.05 refuses them by chance in about 3% of runs.

One property is known in advance. A common factor on all currents leaves `u1` unchanged if the capacitances grow by the factor and the resistance and inductances shrink by it. So `u1` alone can fix only ratios of these values.

## Part 4: the double pendulum

The recordings are [Zenodo 6633719](https://zenodo.org/records/6633719) (CC BY 4.0), described in [arXiv:2205.06231](https://arxiv.org/abs/2205.06231). Only their length, energy and chaos were measured. No forecast was made.

- There are four free swings of a double pendulum of 150 to 209 s, with 1,000 samples per second. Angles and speeds of both arms are recorded.
- The energy comes from the published fitted equations. Friction takes about 20% of it in 5 s. Above the rest position it starts near 0.28 to 0.37 J (median of the first 5 s).
- In the frictionless equations, 22% of random states are chaotic at 0.3 J, 94% at 0.4 J and none at 0.2 J. A state counts as chaotic if its exponent over 35 s is above 0.3 per second.
- The recordings are therefore chaotic for at most about their first 5 s, which is less than 4 LT. The rest is regular motion. They cannot test a forecaster for chaos.
- The driven recording 1 has 0.10 to 0.27 J, and recording 2 has about 0.01 J. Both are below the chaotic range.

**Does friction break the stored library?** Not in principle: the equations with friction do not depend on time, so equal states have equal futures. But a swing passes each energy one time, so one recording never returns to an old state. The library must hold many launches. In a simulation with 10 s from each launch at 1 J, the median distance to the nearest stored state is 0.11 standard deviations for 20 launches (10,000 samples), 0.07 for 100 and 0.04 for 1,150. The same number of Lorenz-63 samples gives 0.014. A launch at 1 J stays above 0.4 J for about 30 s.

## Part 5: the filmed launches of the IBM pendulum

The owner chose the 21 launches of the [IBM double pendulum](https://ibm.github.io/double-pendulum-chaotic-dataset) (CDLA Sharing 1.0) for the first real test. This section was committed before any launch was opened.

**Reserved.** `lpcstudy/survey/pendulum_split.py` draws seven launches at random. Nobody opens them before the rules of the later test are fixed.

**The check of the other 14.** It measures only suitability and makes no forecast. The launches are *suitable* if all three rules hold:

| Rule | Limit | Reason |
|---|---|---|
| L1 chaos | The chaotic parts of the 14 launches add up to at least 100 LT | The study tests 1 and 2 LT ahead, and test states must be many LT apart in total |
| L2 share | At least 10 of the 14 launches are chaotic for 5 LT or more | The later test needs chaos in most reserved launches too |
| L3 signal | The noise of each marker coordinate is at most 1% of its standard deviation | This is the noise of the study |

The chaotic part runs from release until the frictionless equations, fitted to the launch, stop to be chaotic. The largest exponent over 40 s must exceed 0.3 per second, as in Part 4.

### Result

**The launches are suitable: all three rules hold.** IBM's own download site no longer answers. The recordings came from a copy in the public repository `erwincoumans/tiny-differentiable-simulator` (commit `a016087`, folder `data/ibm-double-pendulum`), which includes the license. The seven reserved files were not opened. The folder `train_and_test_split` there has pieces of all launches, reserved ones too, so do not open it.

| Rule | Limit | Measured |
|---|---|---|
| L1 chaos | At least 100 LT in total | 1,153 LT |
| L2 share | At least 10 of 14 launches with 5 LT | 14 of 14, with 73 to 96 LT each |
| L3 signal | Noise at most 1% | 0.22% to 0.34%, from the scatter of the measured arm lengths |

Each launch has about 18,000 frames. The equations of a double pendulum with friction explain 99.4% of the variance of the measured accelerations.

**What was done differently from the rules.**

- One fit to all 14 launches gave the equations, not one fit for each launch. The fits to single launches agree with it: the gravity term differs by less than 1%.
- The first run took the picture's vertical axis as the direction of gravity. The equations then fitted badly and no launch looked chaotic. The camera was turned by 90 degrees: at the end of launch 3 the arms swing about the horizontal axis of the picture. The second run uses that axis.
- The filter that gives the accelerations was widened from 17 to 33 frames, because the noise was too large. The total stayed at 1,153 LT.

**Two open points.**

- *Time scale.* With 400 frames per second and the published arm length of 91 mm, the fitted gravity term is 68 per second squared. It should be 108. A true rate near 500 frames per second would explain this, and so would a wrong length. The counts in LT do not depend on it.
- *Friction.* The friction constants change with the energy, so friction proportional to speed is only approximate. The misfit test should find this.

The script and its output are in the project files, folder `dysts-real-data-plan/pendulum`.

## Part 6: do the circuit's equations fit one open board? (2026-12-25)

The question is if the circuit can carry the same test as the pendulum. This check uses only open runs of board 1: runs 81, 101, 110 and 161 (6.00, 7.00, 7.45 and 10.00 V). The limits below were written before any equation was fitted. Known at that time: the file header of run 101, and the noise, range and main frequency of runs 41, 101 and 161.

Fit on the first half of run 101. Judge on its second half and on the other three runs, with the supply voltage changed to the header value and no other change.

| Limit | Passes if |
|---|---|
| L1 Length | At least 100 LT in a run |
| L2 Noise | Independent noise of each sample at most 5% of the standard deviation, in all four state variables |
| L3 Equations | Each of the four balances explains at least 99% of the variance of the measured change over 32 ns (10 samples) |
| L4 Reach | From a state fitted to the last 1 LT, the median forecast of `u1` stays within 0.3 standard deviations for at least 1 LT |

The published equations are tried first, with the nominal and then with fitted values. Additions are allowed if they have a physical reason: a time lag and an offset of a measured channel, a resistance in a branch, a capacitance of the transistor. Each one is listed with its effect. All four limits must pass for "suitable".

**Result: not suitable as it stands.** Limit L3 fails, so the circuit is not ready for a forecast test. All numbers are shares of variance explained. Only runs 81, 101, 110 and 161 of board 1 were used. Runs 1 and 41 are open too. Run 41 was used only for noise and range, before the limits.

| Limit | Result |
|---|---|
| L1 Length | Pass by the published model: a run lasts 3,200 us, and the model's Lyapunov time is 0.03 to 0.15 us. It was not measured on the recording |
| L2 Noise | Pass: 1.0% to 3.4% |
| L3 Equations | Fail, see below |
| L4 Reach | Not measured, because no equations passed L3 |

- *Published equations with nominal values.* The explained share is negative for all four balances and all four runs, for example -4.4 for `u1`, -0.3 for the base current and -0.1 for the collector current at 7.00 V. The equations as written do not describe the recorded signals.
- *With physical additions, fitted to the first half of run 101.* The common-node balance reaches 0.975 on the second half of run 101, 0.942 at 6.00 V, 0.972 at 7.45 V and 0.970 at 10.00 V. The measurement noise would allow 0.99. The base current reaches 0.968 to 0.983. The collector current reaches 0.968 to 0.970, and 0.714 at 10.00 V.
- *What the additions show.* A stray capacitance across the 220 uH inductor raises the common-node balance from 0.890 to 0.975 and brings the fitted values near the nominal ones. Both current channels contain about -3.5 mA for each volt of `u1`. That looks like leakage of the common voltage in the current amplifiers, whose real signal is only 2 mV per mA.
- *Tried without success.* Extra time lags of the voltages (0.977, and 0.950 at 6.00 V). A transistor model with stored charge (Ebers-Moll, five states) gave no usable fit: its fit did not converge. The recorded collector voltage goes down to -1.8 V, which that model does not allow, so the readout of this channel is probably distorted too.

**Meaning.** A forecast test needs a better transistor model and a model of the amplifiers. Both would be fitted from the same recordings. No reserved run was opened. The scripts are in the project files, folder `dysts-real-data-plan/circuit`.

## Part 7: can the swinging stick carry the test? (2026-12-25)

The limits below were written before any image was opened. Known at that time: the list of file names, and the appendix of the source paper.

**Source.** Chen and others, "Discovering State Variables Hidden in Experimental Data", Zenodo 6653856 (CC BY 4.0). Two aluminum sticks turn on bearings. The first stick is 24 cm long and turns about a point 17.5 cm from its longer end. The second is 18 cm long and turns about a point 10.1 cm from its longer end. The paper gives a total mass of 248 g without batteries, but not the mass of each stick. A person starts the motion by hand. The camera took 240 images each second. The published images are reduced to 60 each second and 128 by 128 pixels. The set has 85 clips of 1,212 images, which is 20.2 s for each clip. The paper reports 23 videos of 140 s, so several neighboring clips can come from one video.

**Reserved.** Clips 41 to 68, one block chosen at random (`lpcstudy/survey/stick_split.py`). They stay unopened.

**Limits.** Equations are fitted on some open clips and judged on other open clips. LT is one Lyapunov time.

| Limit | Passes if |
|---|---|
| S1 Length | A clip lasts at least 10 LT, with the LT from the fitted equations |
| S2 Angles | Both angles are read in at least 99% of the images, with independent noise of at most 1 degree each |
| S3 Time base | At most 1% of the images are repeated or missing |
| S4 Equations | The equations explain at least 99% of the variance of the measured change of each angular velocity over 0.1 s |
| S5 Reach | From a state fitted to the last 0.5 s, the median error of each angle stays below 30 degrees for at least 1 LT |

The equations are those of two rigid arms on fixed bearings, with the turning points inside the arms, plus friction in the bearings. Additions need a physical reason and are listed. All five limits must pass for "suitable".

**Result: four limits pass, S1 fails.** By the rule above the swinging stick is not suitable as it stands, because one clip is too short. Opened: clips 0, 1, 2, 5, 10, 15, 20, 30, 35, 70, 75 and 84, and six images at the ends of every other open clip. No reserved clip was opened. Equations were fitted to clips 0, 2, 10 and 20 and judged on clips 1, 5, 15 and 84.

| Limit | Result |
|---|---|
| S1 Length | **Fail.** The mean growth rate along eight filmed clips is 0.38 per second (0.20 to 0.64), so 1 LT is about 2.6 s and a clip of 20.2 s lasts 7.8 LT |
| S2 Angles | Pass. 23 of 14,544 images were misread (0.16%), all in clips 30 and 75. Independent noise: about 0.01 and 0.02 degrees (0.02 and 0.04 in clip 75) |
| S3 Time base | Pass. No repeated image, and no jump that a missing image would cause |
| S4 Equations | Pass, the second arm narrowly: 99.7% and 99.0% (99.1% with the constants of the first fit). By clip, the second arm has 98.7% to 99.4% |
| S5 Reach | Pass. Median error after 1 LT: 7.8 and 8.1 degrees, 72 starts. Median time until either angle is 30 degrees off: 4.1 s |

- *How the angles are read.* The program draws two sticks over the empty scene and moves them until the drawing matches the image.
- *Addition with a physical reason.* A torque between the sticks that depends only on the angle between them, given by 48 values. It pulls the short end of stick 2 toward the pivot when the sticks overlap. Magnets in the sticks would do this, but the source does not say so. Without it the equations explain only 42% for the second arm.
- *Check of the constants.* The fitted ratio of the moments of inertia is 6.0. The published lengths with uniform sticks give about 5.4.
- *Correction (same day).* An earlier version of this page said that the camera moves in clips 30, 35 and 75. That is wrong. The camera does not move within a clip, but its height differs between videos, and the first calibration missed that. With the corrected reader (`lpcstudy/survey/stick_images.py`), clips 0, 30, 70 and 75 have no misread image. On clips 35 and 70 the first reader gave only 95.6% for the second arm.
- *Joining clips.* The last image of an open clip never matches the first image of another one, so the clips cannot be joined.

**Decision of the owner (2026-12-25).** The limit of 10 LT applies to all clips together, not to one clip. The 28 reserved clips together last about 220 LT, so S1 passes in this form. The limit was changed after the result was known.
