"""Practice or run the swinging-stick test.

Usage::

    python3 tools/stick_test.py read --images IMAGES --angles ANGLES CLIP ...
    python3 tools/stick_test.py practice --angles ANGLES --out OUT --fold 0
    python3 tools/stick_test.py judge --out OUT
    python3 tools/stick_test.py freeze --angles ANGLES --out OUT
    python3 tools/stick_test.py test --angles ANGLES --out OUT

``read`` turns the images of a clip, ``IMAGES/<clip>/<image>``, into angles.
``practice`` forecasts one of four groups of open clips from constants that
are fitted to the other groups. ``judge`` joins the groups and applies the
rules. ``freeze`` writes the constants that the test uses. ``test`` opens the
reserved clips. It runs one time, after the owner's approval, and reading a
reserved clip needs ``--reserved``. The rules are in
``docs/agent/notes/2026-12-25-stick-test-rules.md``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

from lpcstudy.survey.stick import Clip, make_clip
from lpcstudy.survey.stick_fit import explained_changes, fit_constants
from lpcstudy.survey.stick_forecast import Library, forecast_clip, usual_moment
from lpcstudy.survey.stick_images import load_images, read_angles
from lpcstudy.survey.stick_rules import (
    Reference,
    judge_amplifier,
    judge_law,
    judge_source,
    resample_clips,
)
from lpcstudy.survey.stick_split import CLIPS, reserved_clips
from lpcstudy.survey.stick_theory import push_strength

SEED = 20261225
FOLDS = 4
NOISES = (0.03, 0.01)
"""Added noise of a reading (rad). The first gives the main verdict."""

MOST_MISREADS = 0.01
FROZEN = ROOT / "lpcstudy" / "survey" / "stick_frozen.json"


def main() -> int:
    """Run the chosen step."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("clips", type=int, nargs="*")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--angles", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fold", type=int, choices=range(FOLDS))
    parser.add_argument("--reserved", action="store_true")
    args = parser.parse_args()
    STEPS[args.step](args)
    return 0


def read(args: argparse.Namespace) -> None:
    """Read the angles of some clips and store them."""
    args.angles.mkdir(parents=True, exist_ok=True)
    for clip in args.clips:
        images = load_images(args.images, clip, reserved=args.reserved)
        found = read_angles(images)
        np.savez(
            args.angles / f"{clip}.npz",
            angles=found.angles,
            misfit=found.misfit,
            misread=found.misread,
        )
        print(clip, "misread", int(found.misread.sum()), flush=True)


def practice(args: argparse.Namespace) -> None:
    """Forecast one group of open clips from the other groups."""
    clips = load_clips(args.angles, open_clips())
    tested = {n: clips[n] for n in list(clips)[args.fold :: FOLDS]}
    others = [x for n, x in clips.items() if n not in tested]
    constants = fit_constants(others)
    share = explained_changes(list(tested.values()), constants)
    print("explained", share, flush=True)
    usual = {x: usual_moment(others, constants, x) for x in NOISES}
    found = forecast_all(
        tested, others, constants, usual, args.out / f"clips{args.fold}"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stored = {"results": found, "usual": usual, "constants": constants}
    (args.out / f"fold{args.fold}.pkl").write_bytes(pickle.dumps(stored))


def judge(args: argparse.Namespace) -> None:
    """Join the groups of the practice and apply the rules.

    The strength of the pushes for one group comes from the other groups.
    """
    folds = load_folds(args.out)
    runs = []
    for noise in NOISES:
        results, references = [], []
        for index, fold in enumerate(folds):
            others = [x for k, x in enumerate(folds) if k != index]
            strength = strength_of(others, noise)
            own = list(fold["results"][noise].values())
            results += own
            references += [Reference(strength, *fold["usual"][noise])] * len(
                own
            )
        runs.append((results, references))
    report(runs, args.out / "practice.json")


def freeze(args: argparse.Namespace) -> None:
    """Fit the constants to all open clips and write what the test needs."""
    clips = load_clips(args.angles, open_clips())
    constants = fit_constants(list(clips.values()))
    folds = load_folds(args.out)
    levels = {}
    for noise in NOISES:
        factors, law = usual_moment(list(clips.values()), constants, noise)
        levels[str(noise)] = {
            "strength": strength_of(folds, noise),
            "factors": factors.tolist(),
            "law": law,
        }
    frozen = {
        "constants": constants.tolist(),
        "levels": levels,
    }
    FROZEN.write_text(json.dumps(frozen, indent=1) + "\n")


def test(args: argparse.Namespace) -> None:
    """Forecast the reserved clips with the frozen constants."""
    frozen = json.loads(FROZEN.read_text())
    constants = np.array(frozen["constants"])
    stored = list(load_clips(args.angles, open_clips()).values())
    tested = load_clips(args.angles, sorted(reserved_clips()))
    levels = {
        noise: Reference(
            level["strength"], np.array(level["factors"]), level["law"]
        )
        for noise in NOISES
        for level in [frozen["levels"][str(noise)]]
    }
    usual = {noise: (x.factors, x.law) for noise, x in levels.items()}
    found = forecast_all(tested, stored, constants, usual, args.out / "clips")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reserved.pkl").write_bytes(pickle.dumps(found))
    runs = [
        (list(found[x].values()), [levels[x]] * len(tested)) for x in NOISES
    ]
    report(runs, args.out / "reserved.json")


def open_clips() -> list[int]:
    """Return the numbers of the clips that are not reserved."""
    return [n for n in range(CLIPS) if n not in reserved_clips()]


def load_clips(folder: Path, numbers: list[int]) -> dict[int, Clip]:
    """Load stored angles. Leave out clips with too many misread images."""
    clips = {}
    for number in numbers:
        stored = np.load(folder / f"{number}.npz")
        if stored["misread"].mean() > MOST_MISREADS:
            print("left out, too many misread images:", number)
            continue
        clips[number] = make_clip(stored["angles"])
    return clips


def forecast_all(tested, stored, constants, usual, folder: Path) -> dict:
    """Forecast each clip at both noise levels.

    Each result is stored, so an interrupted run continues where it stopped.
    """
    folder.mkdir(parents=True, exist_ok=True)
    library = Library(stored)
    found = {noise: {} for noise in NOISES}
    for noise in NOISES:
        for number, clip in tested.items():
            place = folder / f"{noise}-{number}.pkl"
            if place.exists():
                found[noise][number] = pickle.loads(place.read_bytes())
                continue
            result = forecast_clip(
                clip,
                library,
                constants,
                seed=SEED + number,
                noise=noise,
                typical=usual[noise][0],
            )
            found[noise][number] = result
            place.write_bytes(pickle.dumps(result))
            print(
                noise,
                number,
                "error / law",
                np.round(result.size() / result.law, 2).tolist(),
                "misfit",
                round(float(np.median(result.misfit)), 2),
                flush=True,
            )
    return found


def load_folds(folder: Path) -> list[dict]:
    """Load the groups that this tool stored during practice."""
    return [
        pickle.loads((folder / f"fold{k}.pkl").read_bytes())
        for k in range(FOLDS)
    ]


def strength_of(folds: list[dict], noise: float) -> float:
    """Estimate the push strength from the mean errors of some groups."""
    results = [x for fold in folds for x in fold["results"][noise].values()]
    mean = np.concatenate([x.errors.mean(axis=1) for x in results])
    return push_strength(mean, np.concatenate([x.push for x in results]))


def report(runs: list, path: Path) -> None:
    """Apply all rules, then print and store the result."""
    order = resample_clips(len(runs[0][0]), SEED)
    summary = {
        str(noise): judge_law(results, order)
        | {"unfinished_fits": sum(x.unfinished_fits for x in results)}
        for noise, (results, _) in zip(NOISES, runs, strict=True)
    }
    summary["C1"] = judge_source(runs, order)
    summary["C2"] = judge_amplifier(*runs[0], order)
    path.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


STEPS = {
    "read": read,
    "practice": practice,
    "judge": judge,
    "freeze": freeze,
    "test": test,
}


if __name__ == "__main__":
    sys.exit(main())
