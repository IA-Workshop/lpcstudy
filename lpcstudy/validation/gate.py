"""Decide if the checks permit the hypothesis tests."""

from __future__ import annotations


def gate_status(validation: dict, v7: dict) -> dict[str, bool]:
    """Return the pass flags of the validation gate.

    The gate covers V1, V2, V4, V5, V6 and V7. V3 is only reported. V7, the
    estimator efficiency (:func:`v7.v7_efficiency`), needs
    the noise sweep of E1, so the gate is final only after E1. The limits
    are those of v3, section 6:

    * V1: both relative errors below 1e-4.
    * V2: the median ratio in [0.8, 1.2].
    * V5: the largest deviation below 0.01.
    * V6: the largest difference below 1e-3 sigma_x.

    Parameters
    ----------
    validation : dict
        Validation results of one system (V1 to V6).
    v7 : dict
        The V7 result of the same system. Its ``"pass"`` flag is the V7
        flag.

    Returns
    -------
    dict[str, bool]
        One flag for each check, and the overall ``"gate_pass"``: True if
        and only if V1, V2, V4, V5, V6 and V7 all pass.
    """
    flags = {
        "V1": validation["delay_jacobian_rel_err"] < 1e-4
        and validation["gain_rel_err"] < 1e-4,
        "V2": 0.8 <= validation["crlb_ratio_median"] <= 1.2,
        "V4": bool(validation["convergence"]["pass"]),
        "V5": validation["km_max_abs_dev"] < 0.01,
        "V6": validation["integrator_max_dev_sigma"] < 1e-3,
        "V7": bool(v7["pass"]),
    }
    flags["gate_pass"] = all(flags.values())
    return {k: bool(v) for k, v in flags.items()}
