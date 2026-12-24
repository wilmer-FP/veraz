"""Blind noise estimation, one level per scale.

Camera noise is not white: demosaicing and JPEG correlate it between
neighbouring pixels, so a single number measured at full resolution misses
most of it. Here it is measured on an image pyramid, where each level shows
the noise that lives at that scale.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float32]

LEVELS = 4
# Relative noise of a typical demosaiced photo at each level.
_CAMERA_SHAPE = (1.0, 1.6, 1.4, 0.8)
_BLOCK = 16
# Difference of two Laplacians (Immerkaer, 1996): cancels constant, linear
# and most smooth structure, with unit gain for white noise.
_HIGH_PASS = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6
# The quietest blocks are the ones with least texture. The factor undoes the
# bias of looking at a low quantile of the sample variance of pure noise.
_QUANTILE = 0.02
_QUANTILE_BIAS = 0.905
# How much noise may grow from one scale to the next. White noise halves;
# demosaiced noise grows by about 1.7 once and then falls. Texture grows more,
# so the caps stop it from being taken for noise. The price is that noise
# already smoothed by the camera is underestimated.
_GROWTH = (1.75, 0.9, 0.65)
# Demosaicing hides noise from the high-pass filter of a level, but not from
# the next one: a level is at least this many times as noisy as the next.
_NEXT_LEVEL = 1.4


@dataclass(frozen=True)
class NoiseProfile:
    """Noise standard deviation at each pyramid level, finest first, in [0, 1]."""

    levels: tuple[float, ...]

    def scaled(self, factor: float) -> "NoiseProfile":
        return NoiseProfile(tuple(level * factor for level in self.levels))

    def with_total(self, total: float, trust_shape: bool) -> "NoiseProfile":
        """The same distribution over scales, or a typical one, with another total."""
        base = self if trust_shape else NoiseProfile(_CAMERA_SHAPE[: len(self.levels)])
        return base.scaled(total / base.total)

    @property
    def visible(self) -> float:
        """Noise at the scale where it is strongest."""
        return max(self.levels)

    @property
    def per_level(self) -> tuple[float, ...]:
        """Level to denoise each scale with."""
        following = (*self.levels[1:], 0.0)
        return tuple(max(s, _NEXT_LEVEL * n) for s, n in zip(self.levels, following, strict=True))

    @property
    def total(self) -> float:
        """Standard deviation of a pixel: the bands of all scales together.

        Going from one level to the next removes three quarters of the
        variance of white noise, which is the share that each level adds.
        """
        return math.sqrt(0.75 * sum(s * s for s in self.per_level))


def halve(image: Array) -> Array:
    height, width = image.shape[:2]
    size = (max(1, width // 2), max(1, height // 2))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def _block_means(channel: Array) -> Array:
    rows, columns = (n // _BLOCK for n in channel.shape)
    blocks = channel[: rows * _BLOCK, : columns * _BLOCK].reshape(rows, _BLOCK, columns, _BLOCK)
    return blocks.mean(axis=(1, 3)).ravel()


def _quiet_sigma(image: Array) -> float:
    filtered = cv2.filter2D(image, -1, _HIGH_PASS, borderType=cv2.BORDER_REFLECT)
    energy = np.square(filtered).mean(axis=2).astype(np.float32)
    variance = _block_means(energy)
    clipped = _block_means(((image <= 1 / 255) | (image >= 254 / 255)).any(axis=2).astype(np.float32))
    if (usable := clipped < 0.05).sum() >= 16:  # clipping hides noise
        variance = variance[usable]
    return float(np.sqrt(np.quantile(variance, _QUANTILE)) / _QUANTILE_BIAS)


def estimate_noise(image: Array) -> NoiseProfile:
    """Estimate the noise of an RGB image in [0, 1] without a reference."""
    sigmas: list[float] = []
    level = image
    for index in range(LEVELS):
        if min(level.shape[:2]) < 4 * _BLOCK:
            break
        sigma = _quiet_sigma(level)
        if index:
            sigma = min(sigma, sigmas[-1] * _GROWTH[index - 1])
        sigmas.append(sigma)
        level = halve(level)
    return NoiseProfile(tuple(sigmas) or (0.0,))
