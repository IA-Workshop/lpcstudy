"""Read the angles of the swinging sticks from the published images.

The program draws both sticks over the empty scene and changes the two angles
until the drawing matches the image. Lengths are in pixels. Angles are measured
from the picture's x axis, positive toward its downward y axis.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

from lpcstudy.survey.stick_split import refuse_reserved_clip

FRAMES = 1212
SIZE = 128
ROWS, COLUMNS = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
HEIGHTS = np.arange(73.0, 79.0)
"""Pivot rows that the calibration tries first."""

GRID = 90
"""Angles for each stick in the global search."""

WORSE = 1.25
"""A tracked fit this many times worse than usual starts a global search."""

JUMP = 0.05
"""Change of the step from its neighbors' median that is a misread (rad)."""


@dataclass(frozen=True, slots=True)
class Scene:
    """Hold the pivot, the stick lengths and the brightness of one clip.

    ``long_1`` and ``short_1`` are the ends of stick 1 from the pivot,
    ``hinge`` is the distance to stick 2 on the short side, and ``long_2``
    and ``short_2`` are the ends of stick 2 from the hinge.
    """

    pivot_x: float = 64.6
    pivot_y: float = 76.7
    long_1: float = 49.7
    short_1: float = 15.6
    hinge: float = 18.65
    long_2: float = 29.3
    short_2: float = 23.2
    half_width: float = 0.86
    softness: float = 0.38
    bright_1: float = 190.0
    bright_2: float = 190.0


@dataclass(frozen=True, slots=True)
class Reading:
    """Hold the angles (rad) of one clip, their misfit and the misreads."""

    angles: np.ndarray
    misfit: np.ndarray
    misread: np.ndarray
    scene: Scene


def load_images(
    folder: Path, clip: int, *, reserved: bool = False
) -> np.ndarray:
    """Return the green channel of all images of a clip.

    Refuse a reserved clip unless ``reserved`` is true.
    """
    if not reserved:
        refuse_reserved_clip(clip)
    images = []
    for frame in range(FRAMES):
        path = next((folder / str(clip)).glob(f"{frame}.*"))
        images.append(np.asarray(Image.open(path).convert("RGB"))[..., 1])
    return np.stack(images).astype(np.float32)


def read_angles(images: np.ndarray) -> Reading:
    """Calibrate the scene and follow both sticks through a clip."""
    empty = np.median(images, axis=0)
    scene = calibrate(images, empty)
    guesses = search_angles(scene, images, empty)
    probe = np.arange(0, len(images), 20)
    costs = [fit_angles(scene, images[i], empty, guesses[i])[1] for i in probe]
    usual = float(np.median(costs))
    first, start = _steady_start(
        scene, images, empty, guesses, probe[np.argsort(costs)]
    )
    angles = np.zeros((len(images), 2))
    misfit = np.zeros(len(images))

    def follow(frames: range, before: np.ndarray, now: np.ndarray) -> None:
        """Fit each frame from the straight continuation of the last two."""
        for frame in frames:
            image = images[frame]
            found, cost = fit_angles(scene, image, empty, 2 * now - before)
            if cost > WORSE * usual:
                other, lower = fit_angles(scene, image, empty, guesses[frame])
                if lower < 0.85 * cost:
                    found, cost = now + wrap(other - now), lower
            angles[frame], misfit[frame] = found, cost
            before, now = now, found

    follow(range(first, len(images)), 2 * start[0] - start[1], start[0])
    follow(range(first - 1, -1, -1), start[2], start[1])
    return Reading(angles, misfit, find_misreads(angles), scene)


def calibrate(images: np.ndarray, empty: np.ndarray) -> Scene:
    """Fit the pivot, lengths and brightness to 30 images of a clip.

    The camera height differs between videos, so several heights are tried.
    """
    probe = np.linspace(5, len(images) - 6, 30).round().astype(int)
    images = images[probe]
    trials = []
    for height in HEIGHTS:
        scene = replace(Scene(), pivot_y=float(height))
        guesses = search_angles(scene, images[::3], empty)
        costs = [
            fit_angles(scene, image, empty, guess)[1]
            for image, guess in zip(images[::3], guesses, strict=True)
        ]
        trials.append((np.median(costs), scene))
    scene = min(trials, key=lambda trial: trial[0])[1]
    units = np.array([1, 1, 1, 1, 1, 1, 1, 0.2, 0.2, 20, 20])
    for _ in range(3):
        guesses = search_angles(scene, images, empty)
        angles = [
            fit_angles(scene, image, empty, guess)[0]
            for image, guess in zip(images, guesses, strict=True)
        ]

        def residual(values: np.ndarray, angles=angles) -> np.ndarray:
            """Return the brightness errors of all images."""
            trial = Scene(*values)
            drawn = [draw(trial, pair, empty) for pair in angles]
            return (np.stack(drawn) - images).ravel()

        values = [getattr(scene, x.name) for x in fields(Scene)]
        found = least_squares(
            residual,
            values,
            x_scale=units,
            loss="soft_l1",
            f_scale=8,
            max_nfev=5,
        )
        scene = Scene(*map(float, found.x))
    return scene


def draw(
    scene: Scene,
    angles: np.ndarray,
    empty: np.ndarray,
    rows: np.ndarray = ROWS,
    columns: np.ndarray = COLUMNS,
) -> np.ndarray:
    """Return the empty scene with both sticks drawn over it."""
    axis_1, axis_2 = [np.array([np.cos(x), np.sin(x)]) for x in angles]
    pivot = np.array([scene.pivot_x, scene.pivot_y])
    joint = pivot - scene.hinge * axis_1
    image = empty
    for center, axis, long, short, bright in (
        (pivot, axis_1, scene.long_1, scene.short_1, scene.bright_1),
        (joint, axis_2, scene.long_2, scene.short_2, scene.bright_2),
    ):
        x, y = columns - center[0], rows - center[1]
        along = np.clip(x * axis[0] + y * axis[1], -short, long)
        distance = np.hypot(x - along * axis[0], y - along * axis[1])
        edge = (distance - scene.half_width) / (0.6 * scene.softness)
        cover = 1 / (1 + np.exp(np.clip(edge, -30, 30)))
        image = image + (bright - image) * cover
    return image


def search_angles(
    scene: Scene, images: np.ndarray, empty: np.ndarray
) -> np.ndarray:
    """Return the best pair of angles on a 4-degree grid for each image."""
    grid = 2 * np.pi * np.arange(GRID) / GRID
    pairs = np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)
    # Half resolution. Wider edges make up for the coarse grid.
    small = _halve(empty)
    soft = replace(scene, softness=1.6)
    rows, columns = ROWS[::2, ::2] + 0.5, COLUMNS[::2, ::2] + 0.5
    drawn = np.stack(
        [
            (draw(soft, pair, small, rows, columns) - small).ravel()
            for pair in pairs
        ]
    ).astype(np.float32)
    seen = (_halve(images) - small).reshape(len(images), -1)
    cost = (drawn**2).sum(1) - 2 * seen.astype(np.float32) @ drawn.T
    return pairs[cost.argmin(axis=1)]


def _halve(images: np.ndarray) -> np.ndarray:
    """Average blocks of 2 by 2 pixels."""
    shape = (*images.shape[:-2], SIZE // 2, 2, SIZE // 2, 2)
    return images.reshape(shape).mean(axis=(-3, -1))


def fit_angles(
    scene: Scene, image: np.ndarray, empty: np.ndarray, angles: np.ndarray
) -> tuple[np.ndarray, float]:
    """Fit both angles by damped least squares.

    Return them with the root-mean-square brightness error.
    """
    step, damping = 0.004, 1e-2
    error = (draw(scene, angles, empty) - image).ravel()
    for _ in range(25):
        slopes = np.stack(
            [
                (draw(scene, angles + step * unit, empty) - image).ravel()
                - error
                for unit in np.eye(2)
            ]
        )
        slopes /= step
        normal = slopes @ slopes.T
        damped = normal + damping * np.diag(np.diag(normal))
        change = -np.linalg.solve(damped, slopes @ error)
        trial = angles + np.clip(change, -0.15, 0.15)
        after = (draw(scene, trial, empty) - image).ravel()
        if after @ after < error @ error:
            angles, error, damping = trial, after, damping / 5
            if np.abs(change).max() < 2e-5:
                break
        else:
            damping *= 6
            if damping > 1e4:
                break
    return angles, float(np.sqrt(np.mean(error**2)))


def _steady_start(scene, images, empty, guesses, order):
    """Return a frame where three neighbors agree, and its two angles.

    The result is the frame and the angles at it, before it and after it.
    """
    for frame in order:
        if not 2 < frame < len(images) - 3:
            continue
        before, now, after = [
            fit_angles(scene, images[i], empty, guesses[i])[0]
            for i in (frame - 1, frame, frame + 1)
        ]
        back, ahead = wrap(now - before), wrap(after - now)
        near = max(np.abs(back).max(), np.abs(ahead).max()) < 0.2
        if near and np.abs(ahead - back).max() < 0.03:
            return int(frame), (now - back, now, now + ahead)
    raise ValueError("no frame has a steady neighborhood")


def find_misreads(angles: np.ndarray) -> np.ndarray:
    """Mark the images where an angle jumps against its neighbors."""
    steps = np.diff(angles, axis=0, prepend=angles[:1])
    steps[0] = steps[1]
    usual = median_filter(steps, size=(9, 1), mode="nearest")
    return (np.abs(steps - usual) > JUMP).any(axis=1)


def wrap(angles: np.ndarray) -> np.ndarray:
    """Return angles between -pi and pi."""
    return (angles + np.pi) % (2 * np.pi) - np.pi
