"""Decide if the checks permit the hypothesis tests."""

from __future__ import annotations


def gate_status(validation: dict, v7: dict) -> dict[str, bool]:
    """Return the pass flags of the validation gate.

    V3 is only reported, so it has no flag. V7 needs the noise sweep of E1, so
    the gate is final only after E1. The limits are those of v3, section 6.

    Parameters
    ----------
    validation : dict
        Validation results of one system (V1 to V6).
    v7 : dict
        The V7 result of the same system.

    Returns
    -------
    dict[str, bool]
        One flag for each check, and ``"gate_pass"``: True if all pass.
    """
    flags = {
        "V1": validation["delay_jacobian_rel_err"] < 1e-4
        and validation["gain_rel_err"] < 1e-4,
        "V2": 0.8 <= validation["crlb_ratio_median"] <= 1.2,
        "V4": bool(validation["convergence"]["pass"]),
        "V5": validation["km_max_abs_dev"] < 0.01,
        # Units of sigma_x.
        "V6": validation["integrator_max_dev_sigma"] < 1e-3,
        "V7": bool(v7["pass"]),
    }
    flags["gate_pass"] = all(flags.values())
    return {k: bool(v) for k, v in flags.items()}
