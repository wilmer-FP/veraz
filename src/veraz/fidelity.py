"""Limits on what a restoration may change, and evidence that it kept them.

Two functions change the image: limit_residual and keep_colour. The rest
only measure, and end up in the report shown next to the result.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float32]

# Window over which noise energy is compared with its expected value.
_WINDOW = 4.0
# Averaged over this distance, noise is negligible and only colour remains.
_COLOUR_SCALE = 12.0


def _blur(values: Array, sigma: float) -> Array:
    return cv2.GaussianBlur(values, (0, 0), sigma, borderType=cv2.BORDER_REFLECT).astype(np.float32)


def limit_residual(before: Array, after: Array, noise: float) -> tuple[Array, float]:
    """Give back what was removed beyond what noise can explain.

    What a denoiser removes is noise plus some detail. If a neighbourhood
    lost energy E and noise accounts for S of it, keeping the fraction S / E
    of the change is what minimises the expected error; it also leaves the
    change within the noise level (the discrepancy principle, applied
    locally). Returns the image and the share of its area where at least a
    fifth of the change was given back.
    """
    residual = before - after
    energy = _blur(np.square(residual).mean(axis=2).astype(np.float32), _WINDOW)
    kept = np.minimum(1, noise**2 / np.maximum(energy, 1e-12)).astype(np.float32)
    return before - residual * kept[..., None], float((kept < 0.8).mean())


def colour_correction(before: Array, after: Array) -> Array:
    """What to add to after so that every region keeps its average colour."""
    return _blur(before - after, _COLOUR_SCALE)


def keep_colour(before: Array, after: Array) -> Array:
    return after + colour_correction(before, after)


def coarse_difference(before: Array, after: Array, scale: float) -> float:
    """RMS difference, in levels of 255, once details below scale are gone."""
    return float(np.sqrt(np.square(_blur(before, scale) - _blur(after, scale)).mean()) * 255)


def structure_in_residual(before: Array, after: Array) -> float:
    """Correlation between what was removed and the edges of the result.

    Close to 0 when only noise was removed; it grows when the removed part
    follows the shapes of the picture, which means that detail went with it.
    """
    size = 8
    residual = np.square(before - after).mean(axis=2)
    gray = after.mean(axis=2)
    gradient = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    height, width = (n // size * size for n in gray.shape)
    shape = (height // size, size, width // size, size)
    removed = np.sqrt(residual[:height, :width].reshape(shape).mean(axis=(1, 3))).ravel()
    edges = gradient[:height, :width].reshape(shape).mean(axis=(1, 3)).ravel()
    if removed.std() < 1e-6 or edges.std() < 1e-6:
        return 0.0
    return max(0.0, float(np.corrcoef(removed, edges)[0, 1]))


def colour_shift(before: Array, after: Array) -> float:
    """Largest change of a region's average colour, in levels of 255."""
    return float(np.abs(_blur(before, _COLOUR_SCALE) - _blur(after, _COLOUR_SCALE)).max() * 255)


def overshoot(before: Array, after: Array, margin: float = 8 / 255) -> float:
    """Share of pixels outside the range of their neighbourhood: halos."""
    kernel = np.ones((5, 5), np.uint8)
    low, high = cv2.erode(before, kernel), cv2.dilate(before, kernel)
    return float(((after < low - margin) | (after > high + margin)).any(axis=2).mean())


@dataclass(frozen=True)
class Check:
    """One measured statement about the result."""

    name: str
    passed: bool
    value: str
    detail: str
