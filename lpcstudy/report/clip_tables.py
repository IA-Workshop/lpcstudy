"""Print how the error clip affects each verdict."""

from __future__ import annotations

from lpcstudy.report.formatting import format_number
from lpcstudy.sensitivity.error_clip.entries import part_state
from lpcstudy.sensitivity.error_clip.invariance import INVARIANCE_NOT_GUARANTEED

# The *clip* caps each forecast error at 10 sigma_x. The clip column of the
# verdict table shows how much each verdict would move with a cap of
# 20 sigma_x.
# Clip text of a verdict that no clipped entry at the reference horizon
# H_ref feeds.
CLIP_NONE = "—"
# Mark of a verdict that is sensitive to the clip.
CLIP_MARK = "CLIP-SENSITIVE"


def _invariance_text(label: str) -> str:
    """Return "invariant" for the label "exact", else the label itself."""
    return "invariant" if label == "exact" else label


def _parts_text(entry: dict) -> str:
    """Return the ``clip`` text of one criterion from its parts.

    A *part* is one decided piece of a criterion (see
    ``entries.part_state``). A part *fires* if it is sensitive to
    the clip. Δ is the change of the estimate, and hw the half-width of
    its interval. The text lists each fired part with its ratio and its
    verdict at 20 sigma_x. Otherwise the text is ``—`` if no computed part
    has a clipped input, or ``ok (|Δ|/hw = x)`` with the largest ratio. The
    text lists each part that was not computed, with its reason, and never
    reads such a part as ok.
    """
    fired, other, ratios, not_done = [], [], [], []
    for name, part in entry["parts"].items():
        state = part_state(part)
        ratio = part["ratio"]
        label = "|Δ|max/hw" if "delta_bound" in part else "|Δ|/hw"
        if state == "fired":
            what = part.get("verdict_2L") or part["reason"] or "bound"
            fired.append(
                f"{name} ({label} = {format_number(ratio, 2)}; at 20 σ_x: {what})"
            )
        elif state == "not_computed":
            not_done.append(f"{name}: {part['reason']}")
        else:
            other.append(state)
            if ratio is not None:
                ratios.append(ratio)
    text = []
    if fired:
        text.append(f"**{CLIP_MARK}** " + "; ".join(fired))
    elif entry["flag"]:
        # An event of the whole criterion: the parts of H2a(ii) change at
        # 20 sigma_x.
        text.append(
            f"**{CLIP_MARK}** (the parts change at 20 σ_x: "
            f"{entry.get('parts_2L')})"
        )
    if not fired and other:
        if all(s == "none" for s in other):
            text.append(CLIP_NONE)
        else:
            largest = format_number(max(ratios), 2) if ratios else "n/a"
            text.append(f"ok (|Δ|/hw = {largest})")
    if not_done:
        text.append("not computed (" + "; ".join(not_done) + ")")
    return "; ".join(text) if text else CLIP_NONE


def _clip_text(block: dict | None, key: str) -> str:
    """Return the ``clip`` text of table row ``key`` for one system.

    ``block`` is the ``clip_sensitivity`` block of the system, or None.
    """
    if block is None:
        return "n/a"
    if block["status"] != "computed":
        return f"not computed ({block['reason']})"
    if key in ("Q-N", "H3b"):
        n = block["affected_states"][key]
        if n == 0:
            return CLIP_NONE
        return f"{n} states with a clipped H_ref draw (count only)"
    if key in ("H1c", "H3a"):
        # For H3a, the label is the cause text: source, total and H_ref
        # count.
        return _invariance_text(block["invariance"][key])
    entry = block["by_hypothesis"].get(key)
    if entry is None:
        return "n/a"
    text = _parts_text(entry)
    if key == "H2a":
        inv = _invariance_text(block["invariance"]["H2a_i"])
        return f"(i) {inv}; (ii) {text}"
    return text


def clip_cells(results: dict, systems: list[str], key: str) -> str:
    """Return the ``clip`` cell of table row ``key``.

    The cell holds the text of each system, with the pipes escaped.
    """
    text = "; ".join(
        f"{s}: "
        f"{_clip_text(results['systems'][s].get('clip_sensitivity'), key)}"
        for s in systems
    )
    return text.replace("|", "\\|")


# Note under the verdict table: what the ``clip`` column is.
CLIP_NOTE = (
    "Clip sensitivity (the `clip` column; WU-0002.11e, DEC-0017 Q6): "
    "each verdict is recomputed with every clipped PLP error at H_ref "
    "moved from 10 σ_x to 20 σ_x (the same states, draws, proxies, A3 "
    "network, regime tree and bootstrap resamples). "
    f"`{CLIP_MARK}` means 10 |Δ| exceeds the half-width of the "
    "verdict's own interval, or the verdict at 20 σ_x differs (Δ is "
    "the change of the estimate); `—` means no clipped H_ref entry "
    "feeds the verdict; a quantity that cannot be computed says so. It "
    "is reported next to the verdicts and changes none of them; it "
    "marks no result provisional (the clip is part of the estimand, v3 "
    "§4)."
)


def _clip_system_notes(block: dict | None) -> list[str]:
    """Return the notes on the ``clip_sensitivity`` block of one system.

    A block that is absent or not computed gets one note. A computed block
    gets a note for the clipped inputs that stay fixed, and a note for an
    H3a invariance that is not guaranteed.
    """
    if block is None:
        return [
            "no `clip_sensitivity` block (results written before WU-0002.11e)."
        ]
    if block["status"] != "computed":
        return [f"clip sensitivity not computed: {block['reason']}."]
    notes = []
    if block["held_fixed_entries"]:
        notes.append(
            "tree, A3 and KM inputs contain "
            f"{block['held_fixed_entries']} clipped entries; not recomputed."
        )
    if block["invariance"]["H3a"].startswith(INVARIANCE_NOT_GUARANTEED):
        notes.append(f"H3a invariance {block['invariance']['H3a']}.")
    return notes


def clip_lines(results: dict, systems: list[str]) -> list[str]:
    """Return the note about the ``clip`` column under the verdict table.

    The result is ``[]`` if no system has a ``clip_sensitivity`` block
    (older results). Otherwise ``CLIP_NOTE`` tells what the column is, and
    that it is only a report: a fired flag marks nothing provisional. Then
    come the notes on each system. The regime tree, A3 and Kaplan-Meier
    inputs are not computed again.
    """
    blocks = {s: results["systems"][s].get("clip_sensitivity") for s in systems}
    if not any(blocks.values()):
        return []
    lines = ["", CLIP_NOTE]
    for s, block in blocks.items():
        for note in _clip_system_notes(block):
            lines += ["", f"{s}: {note}"]
    return lines
