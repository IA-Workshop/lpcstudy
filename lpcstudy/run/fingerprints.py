"""Record what a run fitted, so that two runs can be compared."""

from __future__ import annotations

from lpc.blend.profile import deployable_profile
from lpc.digests import array_digest
from lpcstudy.config import StudyConfig
from lpcstudy.data.context import SystemContext
from lpcstudy.records import Cell, FittedRules


def context_record(ctx: SystemContext) -> dict:
    """Return ``ctx.meta`` plus the digests of the whitening chain.

    A *digest* is a short fingerprint of the exact bytes of an array. The
    whitening matrices depend on the BLAS kernel (the linear-algebra
    library) of the host. The four digests help find where two computers
    differ:

    * ``state_mean_digest`` differs before BLAS: in the trajectory or in the
      NumPy reduction.
    * ``cov_digest`` differs in the covariance product (the BLAS kernel).
    * ``whiten_digest`` or ``unwhiten_digest`` alone differs in ``eigh``
      (the eigenvalue solver) or in the 3 x 3 products.

    ``ctx.meta`` does not change, because the log and the cached context
    share it.
    """
    return {
        **ctx.meta,
        "state_mean_digest": array_digest(ctx.state_mean),
        "cov_digest": array_digest(ctx.state_cov),
        "whiten_digest": array_digest(ctx.whiten),
        "unwhiten_digest": array_digest(ctx.unwhiten),
    }


def fitted_record(core: Cell, rules: FittedRules, cfg: StudyConfig) -> dict:
    """Build the ``fitted`` block of a system: its fitted rules and their fits.

    The rules A3 (learned allocator) and A5 (regime lookup) are those of v3,
    section 5. These leaves let a reader find where two runs differ:

    * ``nfev`` and ``status`` in each proxy entry: where ``least_squares``
      stopped.
    * ``a5_leaf_digest``: the digest of the leaf ID of the A5 tree for each
      (state, draw), of the calibration split and then of the test split.
    * ``allocator_digest``: the digest of the weights of the A3 network.

    ``core`` is the core cell on which the rules were fitted. The result can
    be written as JSON.
    """
    column = cfg.reference_horizon - 1
    window = cfg.steps_per_lyapunov
    profiles = [
        deployable_profile(
            core.splits[split].evals, rules.proxies, core.noise, window
        )
        for split in ("calibration", "test")
    ]
    chosen = rules.regimes[rules.chosen_regimes]
    return {
        "analog_proxy": vars(rules.proxies.analog),
        "estimation_proxy": vars(rules.proxies.estimation),
        "nu_cap": rules.proxies.nu_cap,
        "chosen_K": rules.chosen_regimes,
        "regime_weights_href": {
            str(k): r.weights[:, column].tolist()
            for k, r in rules.regimes.items()
        },
        "regime_horizons_km_lyapunov": {
            str(k): (r.horizons_km / window).tolist()
            for k, r in rules.regimes.items()
        },
        "a5_leaf_digest": chosen.leaf_digest(*profiles),
        "allocator_digest": rules.predictor.network.weights_digest(),
    }
