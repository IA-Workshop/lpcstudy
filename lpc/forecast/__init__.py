"""Make the two forecasts of a moment, and estimate its conditions.

*CP* (context parroting) is the analog forecast. It copies the future of the
nearest past delay vector. *PLP* (latent-state propagation) is the physics
forecast. It estimates the hidden state, then integrates the known equations.

* ``paths``: integrate the equations and read the observation.
* ``analog``: find the most similar past, and copy what came next.
* ``setup``: hold what both forecasts need, and compile their functions once.
* ``estimates``: estimate the four conditions of a moment from its signal.

Both forecasts start from the noisy delay vector ``X`` of the moment. CP copies
the noisy future of the nearest library vector. PLP estimates the hidden state
``s_hat = psi(X)`` and integrates the equations from there.
"""
