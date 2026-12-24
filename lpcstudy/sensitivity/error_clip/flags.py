"""Write the warnings about the error clip to the run log."""

from __future__ import annotations

import logging

from lpcstudy.sensitivity.error_clip.invariance import (
    INVARIANCE_NOT_GUARANTEED,
    INVARIANCE_OUTSIDE,
)

LOG = logging.getLogger("lpcstudy")


def log_flags(system: str, block: dict) -> int:
    """Write one WARNING line for each fired flag, event and block failure.

    The lines make each flag visible in the log. The events are an H2a part
    set that changes, an H3a statement "not guaranteed", a tier-D statement
    outside the invariance hypothesis, and clipped entries in inputs that
    stay fixed.

    Parameters
    ----------
    system : str
        System name, for the text of the line.
    block : dict
        The ``clip_sensitivity`` result.

    Returns
    -------
    int
        The number of WARNING lines.
    """

    lines = 0
    if block["status"] != "computed":
        LOG.warning(
            "clip sensitivity %s: NOT COMPUTED: %s", system, block["reason"]
        )
        return 1
    for hypothesis, entry in block["by_hypothesis"].items():
        for name, part in entry["parts"].items():
            if part["status"] == "computed" and part["flag"]:
                size = part.get("delta", part.get("delta_bound"))
                LOG.warning(
                    "clip sensitivity %s %s %s: CLIP-SENSITIVE (|delta|/hw = "
                    "%s, delta = %s, at 20 sigma_x: %s; %s of the part's "
                    "inputs clipped at H_ref)",
                    system,
                    hypothesis,
                    name,
                    "n/a" if part["ratio"] is None else f"{part['ratio']:.3g}",
                    "n/a" if size is None else f"{size:.3g}",
                    part.get("verdict_2L") or part["reason"] or "bound",
                    part["n_clipped_inputs"],
                )
                lines += 1
        if (
            hypothesis == "H2a"
            and entry["flag"]
            and not any(p["flag"] for p in entry["parts"].values())
        ):
            LOG.warning(
                "clip sensitivity %s H2a: CLIP-SENSITIVE (the parts of (ii) "
                "change at 20 sigma_x: %s)",
                system,
                entry["parts_2L"],
            )
            lines += 1
    if block["invariance"]["H3a"].startswith(INVARIANCE_NOT_GUARANTEED):
        LOG.warning(
            "clip sensitivity %s H3a: invariance %s",
            system,
            block["invariance"]["H3a"],
        )
        lines += 1
    for name in ("H1c", "H2a_i"):
        if block["invariance"][name] == INVARIANCE_OUTSIDE:
            LOG.warning(
                "clip sensitivity %s %s: outside the invariance hypothesis "
                "(L^2/M <= max(theta_max, r_lin)^2)",
                system,
                name,
            )
            lines += 1
    if block["held_fixed_entries"]:
        LOG.warning(
            "clip sensitivity %s: tree, A3 and KM inputs contain %d clipped "
            "entries; not recomputed",
            system,
            block["held_fixed_entries"],
        )
        lines += 1
    return lines
