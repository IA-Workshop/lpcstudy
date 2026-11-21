"""Figures F1 to F9 of the RQ5 report (RQ5-21), from stored held-out outputs.

Plots values already stored under ``runs/dev/rq5/heldout`` and the per-seed
stores ``runs/dev/rq5/DEV-10`` to ``DEV-14``. It runs no held-out stage and
changes no reading. The one derived quantity is the per-class F1 and the
confusion counts of F6, formed from the stored ``t5b_predictions.npz`` labels;
the macro-F1 so formed is checked against the stored ``f1_lpc`` and ``f1_emp``
and the tool stops if they differ by more than 1e-9.

Every figure carries ``LABEL``: the ``contribution.LABEL`` text for DEV-10 to DEV-14 and
"provisional thresholds".

Usage::

    .venv/bin/python tools/rq5_report_figures.py [--out docs/agent/notes/rq5/figures]

Figures not built as the outline specifies (reasons in the report, section 10):
F7 (mean |phi| per LPC per seed: not stored) and F9 (predicted against oracle
dw*: per-state predictions not stored) are replaced by plots of stored
aggregates and are named ``F7_substitute`` and ``F9_substitute``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lpcstudy import contribution  # noqa: E402
from lpcstudy.rq5.diagnosis import (  # noqa: E402
    LABEL_KEY,
    NOT_PRIMARY,
    PRED_EMP_KEY,
    PRED_LPC_KEY,
    class_f1,
    confusion_counts,
)
from lpcstudy.rq5.interventions import CATEGORIES  # noqa: E402

HELD = ROOT / "runs/dev/rq5/heldout"
STORE = ROOT / "runs/dev/rq5"
SEEDS = tuple(f"DEV-{n}" for n in range(10, 15))
SYSTEMS = ("lorenz63", "rossler", "chua")
NAMES = {"lorenz63": "Lorenz-63", "rossler": "Rössler", "chua": "Chua"}
BLUE, ORANGE, GREEN, PINK, VERMILION = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00",
)
LABEL = contribution.LABEL.format(seed_id="DEV-10 to DEV-14") + "; provisional thresholds"
LT = 30.0
DISPLAY = {"constant": "constant model", "empirical": "empirical model", "lpc": "LPC model",
           "oracle": "oracle"}


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file.

    Parameters
    ----------
    path : Path
        File to read.

    Returns
    -------
    dict[str, Any]
        Parsed content.
    """
    return json.loads(path.read_text())


def stamp_label(fig: plt.Figure) -> None:
    """Write ``LABEL`` under the figure.

    Parameters
    ----------
    fig : plt.Figure
        Figure to stamp.
    """
    fig.text(0.01, -0.04, LABEL, fontsize=7, color="#555555", ha="left", va="top")


def save_figure(fig: plt.Figure, out: Path, name: str) -> None:
    """Stamp, save as PNG (150 dpi) and close a figure.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    out : Path
        Output directory.
    name : str
        File stem.
    """
    stamp_label(fig)
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def style_axes(ax: plt.Axes) -> None:
    """Remove the top and right spines and add a light grid.

    Parameters
    ----------
    ax : plt.Axes
        Axes to style.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.5)


def fig_horizon(out: Path, supporting: dict[str, Any]) -> None:
    """F1 and F2: NMSE(h) and Q(h) to 4 LT.

    Source: ``t5a_supporting.json`` keys ``systems.<s>.S1``.

    Parameters
    ----------
    out : Path
        Output directory.
    supporting : dict[str, Any]
        Parsed ``t5a_supporting.json``.
    """
    for name, kind in (("F1_nmse_horizon", "nmse"), ("F2_q_horizon", "q")):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharex=True)
        for ax, system in zip(axes, SYSTEMS):
            s1 = supporting["systems"][system]["S1"]
            h = np.arange(1, len(s1["q"]) + 1) / LT
            if kind == "nmse":
                for key, color, lab in (("nmse_a5", BLUE, "A5 (LPC hybrid)"),
                                        ("nmse_ngrc", ORANGE, "NGRC")):
                    ax.plot(h, s1[key], color=color, lw=1.6, label=lab)
                    ax.fill_between(h, s1[key + "_lower"], s1[key + "_upper"],
                                    color=color, alpha=0.2, lw=0)
                ax.set_yscale("log")
                ax.set_ylabel("NMSE" if system == "lorenz63" else "")
            else:
                ax.plot(h, s1["q"], color=BLUE, lw=1.6, label="Q(h)")
                ax.fill_between(h, s1["q_lower"], s1["q_upper"], color=BLUE,
                                alpha=0.2, lw=0)
                ax.axhline(1.2, color=VERMILION, lw=1.2, ls="--", label="margin 1.20")
                ax.axhline(1.0, color="#777777", lw=0.8, ls=":", label="Q = 1")
                ax.set_yscale("log")
                ax.set_ylabel("Q = NMSE(A5) / NMSE(NGRC)" if system == "lorenz63" else "")
            ax.axvline(1.0, color="#999999", lw=0.6)
            ax.set_title(NAMES[system], fontsize=10)
            ax.set_xlabel("horizon (Lyapunov times)")
            style_axes(ax)
        axes[0].legend(fontsize=8, frameon=False, loc="upper right")
        if kind == "q":
            for ax in axes:
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.yaxis.set_minor_formatter(ScalarFormatter())
                ax.tick_params(axis="y", which="minor", labelsize=6)
        fig.tight_layout()
        save_figure(fig, out, name)


def fig_sweeps(out: Path, supporting: dict[str, Any]) -> None:
    """F3 (RMST), F4 (noise), F5 (library).

    Source: ``t5a_supporting.json`` keys ``systems.<s>.sweep``. F3 uses the
    ``realized`` S2 row (horizon against the noisy observation, the primary row).

    Parameters
    ----------
    out : Path
        Output directory.
    supporting : dict[str, Any]
        Parsed ``t5a_supporting.json``.
    """
    sizes = (1000, 3162, 10000, 31623, 100000)
    noises = (0.005, 0.01, 0.02, 0.05)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=False)
    for ax, system in zip(axes, SYSTEMS):
        sweep = supporting["systems"][system]["sweep"]
        for method, color, lab in (("a", BLUE, "A5"), ("b", ORANGE, "NGRC")):
            vals = [sweep[f"rho{n:g}_n10000"]["S2"]["realized"][f"rmst_{method}"] / LT
                    for n in noises]
            ax.plot([100 * n for n in noises], vals, "o-", color=color, lw=1.6, label=lab)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0.5, 1, 2, 5])
        ax.set_xticklabels(["0.5", "1", "2", "5"])
        ax.set_xlabel("measurement noise (% of sigma_x)")
        ax.set_ylabel("restricted mean valid time (LT)" if system == "lorenz63" else "")
        ax.set_title(NAMES[system], fontsize=10)
        style_axes(ax)
    axes[0].legend(fontsize=8, frameon=False)
    save_figure(fig, out, "F3_valid_prediction_time")
    for name, xs, keyf, xlab in (
        ("F4_nmse_noise", noises, lambda v: f"rho{v:g}_n10000", "measurement noise (% of sigma_x)"),
        ("F5_nmse_library", sizes, lambda v: f"rho0.01_n{v}", "analog library size"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
        for ax, system in zip(axes, SYSTEMS):
            sweep = supporting["systems"][system]["sweep"]
            x = [100 * v for v in xs] if "noise" in name else list(xs)
            for method, color, lab in (("a", BLUE, "A5"), ("b", ORANGE, "NGRC")):
                ax.plot(x, [sweep[keyf(v)][f"nmse_{method}"]["30"] for v in xs], "o-",
                        color=color, lw=1.6, label=lab)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            if "noise" in name:
                ax.set_xticks([0.5, 1, 2, 5])
                ax.set_xticklabels(["0.5", "1", "2", "5"])
            ax.set_xlabel(xlab)
            ax.set_ylabel("NMSE at 1 LT" if system == "lorenz63" else "")
            ax.set_title(NAMES[system], fontsize=10)
            style_axes(ax)
        axes[0].legend(fontsize=8, frameon=False)
        save_figure(fig, out, name)


def stored_predictions(system: str) -> dict[str, np.ndarray]:
    """Pool labels and predictions over the held-out seeds (origin level).

    Parameters
    ----------
    system : str
        System key.

    Returns
    -------
    dict[str, np.ndarray]
        Category letters under ``y`` (label), ``lpc`` and ``emp`` (predictions).
    """
    cols: dict[str, list] = {"y": [], "lpc": [], "emp": []}
    for seed in SEEDS:
        z = np.load(STORE / seed / system / "rho0.01_n10000" / "t5b_predictions.npz")
        rows, draws = np.nonzero(z[PRED_LPC_KEY] != NOT_PRIMARY)
        for key, src in (("y", z[LABEL_KEY]), ("lpc", z[PRED_LPC_KEY]), ("emp", z[PRED_EMP_KEY])):
            cols[key].append(np.asarray(CATEGORIES)[src[rows, draws]])
    return {k: np.concatenate(v) for k, v in cols.items()}


def class_table(system: str, analysis: dict[str, Any]) -> dict[str, Any]:
    """Confusion counts and per-class F1 over the system's categories.

    The mean per-class F1 is checked against the stored macro-F1 to 1e-9.

    Parameters
    ----------
    system : str
        System key.
    analysis : dict[str, Any]
        Parsed ``t5b_analysis.json``.

    Returns
    -------
    dict[str, Any]
        ``categories``, ``true`` counts and, per model, ``confusion``, ``f1`` and ``predicted``.

    Raises
    ------
    RuntimeError
        If the derived macro-F1 differs from the stored value.
    """
    info = analysis["systems"][system]
    cats = tuple(info["categories"])
    data = stored_predictions(system)
    keep = np.isin(data["y"], cats)
    y = data["y"][keep]
    result = {"categories": cats}
    for name, key, stored in (("lpc", "lpc", "f1_lpc"), ("emp", "emp", "f1_emp")):
        pred = data[key][keep]
        f1 = class_f1(y, pred, cats)
        if abs(float(np.mean(f1)) - info[stored]) > 1e-9:
            raise RuntimeError(f"{system} {stored}: derived {np.mean(f1)} != stored {info[stored]}")
        result[name] = {"confusion": confusion_counts(y, pred, cats), "f1": f1,
                        "predicted": {c: int(np.sum(pred == c)) for c in cats}}
    result["true"] = {c: int(np.sum(y == c)) for c in cats}
    return result


def fig_confusion(out: Path, analysis: dict[str, Any]) -> None:
    """F6: row-normalized confusion matrices, pooled over the five seeds.

    Parameters
    ----------
    out : Path
        Output directory.
    analysis : dict[str, Any]
        Parsed ``t5b_analysis.json``.

    Raises
    ------
    RuntimeError
        If a class has no origins (a row sum of zero).
    """
    systems = [s for s in SYSTEMS if analysis["systems"][s].get("estimable")]
    fig, axes = plt.subplots(len(systems), 2, figsize=(7.0, 3.6 * len(systems)))
    fig.subplots_adjust(hspace=0.45)
    for row, system in enumerate(systems):
        table = class_table(system, analysis)
        for col, (name, lab) in enumerate((("lpc", "LPC model"), ("emp", "empirical model"))):
            ax = axes[row, col]
            counts = np.asarray(table[name]["confusion"], dtype=float)
            if np.any(counts.sum(axis=1) == 0):
                raise RuntimeError(f"{system} {name}: a class has no origins (row sum 0)")
            share = counts / counts.sum(axis=1, keepdims=True)
            ax.imshow(share, vmin=0, vmax=1, cmap="Blues")
            cats = table["categories"]
            for i in range(len(cats)):
                for j in range(len(cats)):
                    ax.text(j, i, f"{share[i, j]:.2f}\n({int(counts[i, j])})", ha="center",
                            va="center", fontsize=7,
                            color="white" if share[i, j] > 0.5 else "black")
            ax.set_xticks(range(len(cats)), cats)
            ax.set_yticks(range(len(cats)), cats)
            ax.set_xlabel("predicted")
            ax.set_ylabel("observed" if col == 0 else "")
            ax.set_title(f"{NAMES[system]}, {lab}", fontsize=9)
    save_figure(fig, out, "F6_confusion_matrices")


def fig_t5d(out: Path, t5d: dict[str, Any]) -> None:
    """F7 substitute: fidelity and deletion rate with 95% intervals, per system.

    Parameters
    ----------
    out : Path
        Output directory.
    t5d : dict[str, Any]
        Parsed ``t5d_analysis.json``.
    """
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    x = np.arange(len(SYSTEMS))
    for k, (key, lab, color) in enumerate((("fidelity", "mean Spearman fidelity", BLUE),
                                           ("deletion", "deletion rate", ORANGE))):
        pts, lo, hi = [], [], []
        for s in SYSTEMS:
            a = t5d["systems"][s]["allocation"][key]
            pts.append(a["mean"] if key == "fidelity" else a["rate"])
            lo.append(a["ci_95"][0])
            hi.append(a["ci_95"][1])
        pts, lo, hi = map(np.asarray, (pts, lo, hi))
        ax.errorbar(x + (k - 0.5) * 0.15, pts, yerr=[pts - lo, hi - pts], fmt="o",
                    color=color, capsize=3, label=lab)
    ax.axhline(0.5, color="#777777", ls=":", lw=0.8)
    ax.set_xticks(x, [NAMES[s] for s in SYSTEMS])
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    style_axes(ax)
    save_figure(fig, out, "F7_substitute_t5d_fidelity")


def fig_budget(out: Path, t5e: dict[str, Any]) -> None:
    """F8: mean relative reduction against the action budget, per system.

    Parameters
    ----------
    out : Path
        Output directory.
    t5e : dict[str, Any]
        Parsed ``t5e_analysis.json``.
    """
    budgets = ("0.1", "0.25", "0.5")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, system in zip(axes, SYSTEMS):
        rows = t5e["systems"][system]["budgets"]
        for key, color, lab in (("lpc", BLUE, "LPC policy"), ("emp", ORANGE, "empirical policy"),
                                ("oracle", GREEN, "oracle")):
            ax.plot([float(b) for b in budgets], [rows[b][key]["reduction"] for b in budgets],
                    "o-", color=color, lw=1.6, label=lab)
        ax.plot([float(b) for b in budgets], [rows[b]["random_reduction"] for b in budgets],
                "o--", color=PINK, lw=1.2, label="random")
        ax.set_xticks([float(b) for b in budgets])
        ax.set_xlabel("budget (share of origins enhanced)")
        ax.set_ylabel("mean relative reduction" if system == "lorenz63" else "")
        ax.set_title(NAMES[system], fontsize=10)
        style_axes(ax)
    axes[0].legend(fontsize=8, frameon=False)
    save_figure(fig, out, "F8_reduction_budget")


def fig_direction(out: Path) -> None:
    """F9 substitute: direction accuracy at 1 LT, per model, one point per seed.

    Source: per-seed ``t5c_analysis.json``.

    Parameters
    ----------
    out : Path
        Output directory.
    """
    models = (("constant", "#777777"), ("empirical", ORANGE), ("lpc", BLUE), ("oracle", GREEN))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, system in zip(axes, SYSTEMS):
        for m, (mod, off) in enumerate((("lib", 0.0), ("noise", 5.0))):
            for k, (model, color) in enumerate(models):
                vals = [
                    load_json(STORE / s / "t5c_analysis.json")["systems"][system][mod]["30"]
                    ["rows"][model]["direction"][0] for s in SEEDS
                ]
                ax.scatter(np.full(len(vals), off + k), vals, color=color, s=14,
                           label=DISPLAY[model] if m == 0 else None)
        ax.set_xticks([1.5, 6.5], ["library 1e4 to 1e5", "noise 1% to 2%"])
        ax.set_title(NAMES[system], fontsize=10)
        ax.set_ylabel("direction accuracy" if system == "lorenz63" else "")
        style_axes(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    save_figure(fig, out, "F9_substitute_direction_accuracy")


def main(argv: list[str]) -> int:
    """Build all figures.

    Parameters
    ----------
    argv : list[str]
        Command-line arguments (``--out`` directory).

    Returns
    -------
    int
        0 on success.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "docs/agent/notes/rq5/figures"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    supporting = load_json(HELD / "t5a/t5a_supporting.json")
    fig_horizon(out, supporting)
    fig_sweeps(out, supporting)
    fig_confusion(out, load_json(HELD / "t5b/t5b_analysis.json"))
    fig_t5d(out, load_json(HELD / "t5d/t5d_analysis.json"))
    fig_budget(out, load_json(HELD / "t5e/t5e_analysis.json"))
    fig_direction(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
