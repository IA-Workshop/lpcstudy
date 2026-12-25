"""Name the rules that choose a weight."""

from __future__ import annotations

# Display label of each allocation rule, by rule ID.
RULE_LABELS: dict[str, str] = {
    "A0": "CP alone",
    "A1": "PLP alone",
    "A2": "Global fixed weight",
    "A3": "Error-predictor allocator (Heuer-inspired)",
    "A4": "LPC closed form (deployable)",
    "A5": "LPC regimes (deployable)",
    "A4o": "LPC closed form (oracle seeds)",
    "A*": "Oracle state-optimal weight",
}
