"""Make the trajectories, the units and the data splits of a run.

* ``starts``: draw the start states of the trajectories of a run.
* ``lyapunov_cache``: keep the Lyapunov exponent of each system in a cache
  file.
* ``context``: hold the record of one system, with its true states and splits.
* ``build``: build the measured record of one system for a run.

The design is docs/study/proposal_and_methods_v3.md (v3), with the data
procedures of docs/study/methods_experimental_procedures_v2.md (Methods v2).
``build`` does three steps:

1. **Units.** A *statistics orbit* is a long trajectory from the start state
   of the system registry. It gives the units of the study:

   * the mean and the standard deviation ``sigma_x`` of the observation;
   * the covariance ``C`` of the state. *Whitened* states are states scaled
     by ``C^{-1/2}``, so that each direction has unit variance;
   * the delay ``tau_d`` and the autocorrelation time (steps);
   * the Lyapunov exponent, which sets the time unit
     (1 Lyapunov time = 30 steps).
2. **Trajectories.** The main trajectory and a separate trajectory for the
   training of the state estimator start from points of the statistics
   orbit that the seed selects (``starts.draw_starts``). Each discards the same
   *burn-in* (the start-up transient). The statistics orbit starts at the
   registry state for each seed, so the units do not depend on the seed.
3. **Splits.** The main trajectory, after the burn-in, has these segments::

       [library segment][gap][construction][gap][calibration][gap][test]

   The library holds the stored past examples of the analog forecaster
   (CP). The construction set fits the rules, the calibration set tunes
   them, and the test set scores them. Each of these three *evaluation
   sets* holds states ``spacing`` steps apart. Each state has a lead of
   ``(D-1) tau_d`` steps (its delay history) and a tail of ``H_max`` steps
   (its forecast check). Each gap is longer than
   ``theiler + (D-1) tau_d + H_max`` steps. Thus no window of one set
   overlaps another set or the library (Methods v2, section M8, leakage
   rules).
"""
