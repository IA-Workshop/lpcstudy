"""Write the warnings about the error clip to the run log."""

from __future__ import annotations

import logging

from lpcstudy.sensitivity.error_clip.invariance import (
    INVARIANCE_NOT_GUARANTEED,
    INVARIANCE_OUTSIDE,
)

LOG = logging.getLogger("lpcstudy")


def _part_warning(name: str, part: dict) -> str:
    """Return the text of one fired flag. ``name`` is criterion and part."""
    size = part.get("delta", part.get("delta_bound"))
    ratio = "n/a" if part["ratio"] is None else f"{part['ratio']:.3g}"
    delta = "n/a" if size is None else f"{size:.3g}"
    return (
        f"{name}: CLIP-SENSITIVE (|delta|/hw = {ratio}, delta = {delta}, at "
        f"20 sigma_x: {part.get('verdict_2L') or part['reason'] or 'bound'}; "
        f"{part['n_clipped_inputs']} of the part's inputs clipped at H_ref)"
    )


def _criterion_warnings(hypothesis: str, entry: dict) -> list[str]:
    """Return the texts of one criterion.

    There is one for each fired part. H2a also gets one if only its set of
    parts changes.
    """
    fired = {
        name: part
        for name, part in entry["parts"].items()
        if part["status"] == "computed" and part["flag"]
    }
    texts = [_part_warning(f"{hypothesis} {n}", p) for n, p in fired.items()]
    if (
        hypothesis == "H2a"
        and entry["flag"]
        and not any(p["flag"] for p in entry["parts"].values())
    ):
        texts.append(
            "H2a: CLIP-SENSITIVE (the parts of (ii) change at 20 sigma_x: "
            f"{entry['parts_2L']})"
        )
    return texts


def _invariance_warnings(statements: dict[str, str]) -> list[str]:
    """Return a text for each tier-D statement that is not "exact"."""
    texts = []
    if statements["H3a"].startswith(INVARIANCE_NOT_GUARANTEED):
        texts.append(f"H3a: invariance {statements['H3a']}")
    texts += [
        f"{name}: outside the invariance hypothesis "
        "(L^2/M <= max(theta_max, r_lin)^2)"
        for name in ("H1c", "H2a_i")
        if statements[name] == INVARIANCE_OUTSIDE
    ]
    return texts


def log_flags(system: str, block: dict) -> int:
    """Write one WARNING line for each fired flag, event and block failure.

    The lines make each flag of the ``clip_sensitivity`` result visible in
    the log. The events are an H2a part set that changes, a tier-D statement
    that is not "exact", and clipped entries in inputs that stay fixed. The
    result is the number of lines.
    """
    if block["status"] != "computed":
        LOG.warning(
            "clip sensitivity %s: NOT COMPUTED: %s", system, block["reason"]
        )
        return 1
    texts = []
    for hypothesis, entry in block["by_hypothesis"].items():
        texts += _criterion_warnings(hypothesis, entry)
    texts += _invariance_warnings(block["invariance"])
    for text in texts:
        LOG.warning("clip sensitivity %s %s", system, text)
    if block["held_fixed_entries"]:
        LOG.warning(
            "clip sensitivity %s: tree, A3 and KM inputs contain %d clipped "
            "entries; not recomputed",
            system,
            block["held_fixed_entries"],
        )
    return len(texts) + bool(block["held_fixed_entries"])
