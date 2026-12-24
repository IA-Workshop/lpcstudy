"""Make the two forecasts of each state, and measure their errors.

*CP* (context parroting) is the analog forecast. It copies the future of the
nearest past delay vector. *PLP* (latent-state propagation) is the physics
forecast. It estimates the hidden state, then integrates the known equations.

The modules, in the order of the data flow:

* ``clipping``: limit very large forecast errors, and count each change.
* ``paths``: integrate the equations from a start state and read the
  observation.
* ``analog``: forecast by analogy: find the most similar past, and copy what
  came next.
* ``draws``: make both forecasts of each state, for many draws of the noise.
* ``moments``: average the forecast errors of each state over the draws of the
  noise.
* ``evaluation``: make the draws that score a blend, with the estimated
  conditions.

A *delay vector* is a short window of past observations. The noisy query
of draw ``r`` is ``X_t^(r) = G(s_t) + rho * z^(r)``. Here ``G(s_t)`` is the
clean delay vector, ``rho`` is the noise level (fraction of sigma_x), and
``z`` is standard normal. CP finds the nearest analog ``i*`` in the library
and copies its noisy future. Its latent state is ``a^(r) = s_(i*)``. PLP
estimates the state ``s_hat^(r) = psi(X_t^(r))`` and integrates the model.

The CP and PLP errors ``e_C`` and ``e_P`` are against the noise-free truth.
They are clipped at ``ERROR_CLIP``, and each clip or replacement is counted
and reported. The oracle needs only the first and second moments of each
state over the draws, which ``moments`` sums chunk by chunk.
"""
