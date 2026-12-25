"""Make the two forecasts of each state, and measure their errors.

*CP* (context parroting) is the analog forecast. It copies the future of the
nearest past delay vector. *PLP* (latent-state propagation) is the physics
forecast. It estimates the hidden state, then integrates the known equations.

* ``clipping``: limit very large forecast errors, and count each change.
* ``paths``: integrate the equations and read the observation.
* ``analog``: find the most similar past, and copy what came next.
* ``draws``: make both forecasts of each state, for many draws of the noise.
* ``moments``: average the errors of each state over the draws.
* ``evaluation``: make the draws that score a blend, with the estimated
  conditions.

Draw ``r`` starts from the noisy delay vector ``X_t^(r) = G(s_t) + rho z^(r)``,
with ``G(s_t)`` the clean one and ``z`` standard normal. CP copies the noisy
future of the nearest library vector. PLP estimates the state
``s_hat^(r) = psi(X_t^(r))``. The errors ``e_C`` and ``e_P`` are against the
noise-free truth. They are clipped at ``ERROR_CLIP``, and each change counts.
"""
