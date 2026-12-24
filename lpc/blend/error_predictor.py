"""Learn the size of each forecast error, and weight the forecasts by it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.state.network import TrainedNetwork, train_mlp


def constant_target_count(
    w_target: np.ndarray, log_t_target: np.ndarray
) -> int:
    """Count the tree targets whose spread is below the ``1e-12`` guard.

    :func:`fit_regime_tree` divides each target by ``std + 1e-12``. For a
    constant target (standard deviation 0, or round-off of order 1e-16),
    the guard is then larger than the spread. This function counts such
    target columns. The targets do not depend on the number of regimes
    ``K``, so the caller counts once for each fit.

    Parameters
    ----------
    w_target, log_t_target : np.ndarray
        The two per-state targets, each of shape ``(n,)``.

    Returns
    -------
    int
        0, 1 or 2.
    """
    targets = np.column_stack([w_target, log_t_target])
    return int(np.sum(targets.std(axis=0) < 1e-12))


@dataclass
class ErrorPredictor:
    """Hold A3, the Heuer-inspired allocator of learned forecast errors.

    Heuer et al. (2026) give the machine-learning (ML) part a second output
    that predicts its own loss. They blend the ML and physics forecasts with
    a ramp on that predicted error. The adaptation here predicts the log
    squared error ``log e^2`` of CP and of PLP from the raw delay vector. It
    combines them by inverse error, ``w = e_P^2 / (e_C^2 + e_P^2)``. This is
    Bates-Granger weighting with learned errors that change with the state.
    The network fits the mean of ``log e^2``. Thus each ``e^2`` in ``w`` is a
    geometric mean of the squared error, not the expected squared error.

    ``weights`` clips the log ratio of the two predicted errors to ``+-50``
    before ``exp``. This overflow guard changes the weight by less than
    ``2e-22``, so it is not counted.

    Attributes
    ----------
    network : TrainedNetwork
        Network that predicts ``log e^2`` of CP, then of PLP, at ``grid``.
    grid : np.ndarray
        Horizons of the network outputs (steps).
    """

    network: TrainedNetwork
    grid: np.ndarray

    @classmethod
    def fit(
        cls,
        inputs: np.ndarray,
        cp_err: np.ndarray,
        plp_err: np.ndarray,
        grid: np.ndarray,
        noise: float,
        width: int,
        epochs: int,
        rng: np.random.Generator,
    ) -> "ErrorPredictor":
        """Train on the construction states and their kept oracle draws.

        Parameters
        ----------
        inputs : np.ndarray
            Noisy delay vectors, shape ``(n, K, D)``, with ``K`` draws and
            delay dimension ``D``.
        cp_err, plp_err : np.ndarray
            Realized errors at ``grid``, shape ``(n, K, nG)``, with ``nG``
            grid horizons.
        grid : np.ndarray
            Horizons of the network outputs (steps).
        noise : float
            Noise level ``rho`` (fraction of sigma_x). It sets the floor
            ``(0.1 rho)^2`` under the logarithm.
        width : int
            Hidden width of the network.
        epochs : int
            Number of training epochs.
        rng : np.random.Generator
            Randomness for the network (see ``network.train_mlp``). The
            caller builds it from ``make_rng(seed, system, embed_dim,
            "allocator")``. The owner is to review this before the freeze.

        Returns
        -------
        ErrorPredictor
            The trained allocator.
        """
        floor = (0.1 * noise) ** 2
        targets = np.concatenate(
            [np.log(cp_err**2 + floor), np.log(plp_err**2 + floor)], axis=-1
        )
        net = train_mlp(
            inputs.reshape(-1, inputs.shape[-1]),
            targets.reshape(-1, targets.shape[-1]),
            width,
            epochs,
            rng,
        )
        return cls(network=net, grid=np.asarray(grid))

    def weights(self, inputs: np.ndarray, horizons: np.ndarray) -> np.ndarray:
        """Return the weights on CP at ``horizons`` for inputs ``(n, E, D)``.

        The result has the shape ``(n, E, len(horizons))``.
        """
        pred = np.asarray(
            self.network.predict(inputs.reshape(-1, inputs.shape[-1]))
        )
        n_grid = len(self.grid)
        log_cp, log_plp = pred[:, :n_grid], pred[:, n_grid:]

        def interp(logs: np.ndarray) -> np.ndarray:
            """Interpolate each row from ``grid`` to ``horizons``."""
            return np.stack(
                [np.interp(horizons, self.grid, row) for row in logs]
            )

        diff = interp(log_cp) - interp(log_plp)  # log(e_C^2 / e_P^2)
        weight = 1.0 / (1.0 + np.exp(np.clip(diff, -50, 50)))
        return weight.reshape(*inputs.shape[:2], len(horizons))
