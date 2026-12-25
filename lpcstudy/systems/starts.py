"""Name the sets of starting guesses that the study compares.

The *two-start fix* and the *three-start fix* come from section 6 of
docs/agent/notes/2026-10-25-v7-diagnosis.md. The frozen pipeline uses the
network start only (``lpc.systems.starts.SINGLE_START``). The extension systems
S2, S4, S5 and S6 use the two-start fix. The same note also tests the number of
iterations of the ``continuation`` start (section 3) and the relative decrease
that counts as a change of basin (section 6, item 4).
"""

from __future__ import annotations

F1_STARTS: tuple[str, ...] = ("network", "pair")
"""Starts of the two-start fix: the network start and the nearest pair."""

F2_STARTS: tuple[str, ...] = ("network", "pair", "continuation")
"""Starts of the three-start fix (not used by default).

The two-start fix plus the window-continuation start.
"""
