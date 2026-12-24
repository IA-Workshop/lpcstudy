"""Read how many worker threads a search of the library can use."""

from __future__ import annotations

import os
import re

THREADS_DEFAULT: int = 4
"""Worker threads of a k-d tree query when ``LPC_THREADS`` is not set."""


def worker_count() -> int:
    """Return the number of worker threads for k-d tree queries.

    The number comes from the environment variable ``LPC_THREADS``. The
    wrappers ``tools/run_tests.sh`` and ``tools/run_preset.sh`` export the
    same thread cap. The function reads the variable at each call. If it is
    not set or empty, the count is 4, as ``${LPC_THREADS:-4}`` in the
    wrappers. The count changes the speed of a query, not its values.

    Returns
    -------
    int
        The worker count.

    Raises
    ------
    ValueError
        If ``LPC_THREADS`` is set and is not an integer from 1 to 99. There
        is no fallback value.
    """
    text = os.environ.get("LPC_THREADS", "")
    if text == "":
        return THREADS_DEFAULT
    if re.fullmatch(r"[1-9][0-9]?", text) is None:
        raise ValueError(
            f"LPC_THREADS must be an integer from 1 to 99, got {text!r}"
        )
    return int(text)
