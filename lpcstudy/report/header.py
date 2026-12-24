"""Print what made the results: commit, seed and platform."""

from __future__ import annotations

import json

from lpcstudy.report.formatting import table_cell


def platform_line(provenance: dict) -> str:
    """Return the ``Platform:`` line of the header.

    The line names the CPU model and the kernel that each OpenBLAS library
    chose at run time. The kernel can change the last digits of a
    floating-point sum. Thus a reader who compares runs needs it.

    A failed probe never shows as a value. An unknown model shows its
    source and the read error. A failed BLAS probe prints ``BLAS probe
    failed (<error>)``. A failed library prints ``<library> unknown
    (<error>)``.

    Parameters
    ----------
    provenance : dict
        The provenance block. A block with neither ``cpu`` nor ``blas``
        (schema ``/1``, older output) gives ``Platform: not recorded``.

    Returns
    -------
    str
        ``Platform: CPU <model> · BLAS <library> <corename>, ...``. It
        reads ``BLAS none mapped`` if the probe worked and found no
        OpenBLAS.
    """
    if "cpu" not in provenance and "blas" not in provenance:
        return "Platform: not recorded"
    cpu, blas = provenance.get("cpu", {}), provenance.get("blas", {})
    model = cpu.get("model", "unknown")
    if model == "unknown" or cpu.get("error"):
        detail = ", ".join(
            str(x)
            for x in (f"source {cpu.get('source', 'none')}", cpu.get("error"))
            if x
        )
        model = f"{model} ({detail})"
    elif cpu.get("source", "/proc/cpuinfo") != "/proc/cpuinfo":
        model = f"{model} (source {cpu['source']})"
    if blas.get("error"):
        text = f"BLAS probe failed ({blas['error']})"
    else:
        parts = [
            (
                f"{entry['library']} unknown ({entry['error']})"
                if entry.get("error")
                else f"{entry['library']} {entry['corename'] or 'unknown'}"
            )
            for entry in blas.get("libraries", [])
        ]
        text = "BLAS " + (", ".join(parts) or "none mapped")
    return f"Platform: CPU {model} · {text}"


def header_lines(provenance: dict | None) -> list[str]:
    """Return the Markdown lines of the provenance header of RESULTS.md.

    The header names the seed and the code that made the file. Thus no
    reader takes a development run for a confirmatory run. See the rules
    LPC.PC.13 (regeneration and promotion) and LPC.PC.18 (provenance and
    determinism) in docs/agent/governance/project-constitution.md.

    Parameters
    ----------
    provenance : dict or None
        The ``results["provenance"]`` block, used as stored. None for
        output from before the block existed.

    Returns
    -------
    list[str]
        The label line, the ``Platform:`` line, a table with two columns
        of each key except ``config``, and the full configuration as JSON
        in a ``<details>`` block.
    """
    if provenance is None:
        return [
            "**UNPROMOTED** · provenance absent "
            "(output written before WU-0001)"
        ]
    label = provenance["label"]
    lines = [
        (
            f"**{label}**"
            if "UNPROMOTED" in label
            else f"**{label}** · **UNPROMOTED**"
        ),
        "",
        platform_line(provenance),
        "",
        "| Provenance | Value |",
        "|---|---|",
    ]
    lines += [
        f"| {key} | {table_cell(value)} |"
        for key, value in provenance.items()
        if key != "config"
    ]
    lines += [
        "",
        "<details><summary>Full configuration</summary>",
        "",
        "```json",
        json.dumps(provenance["config"], indent=2),
        "```",
        "",
        "</details>",
    ]
    return lines
