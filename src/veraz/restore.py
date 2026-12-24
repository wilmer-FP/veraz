"""The restorations.

The faithful ones are all built the same way: they alternate a prior, which
proposes a cleaner image, with a step that pulls the proposal back to what
the input allows (Plug-and-Play restoration, Venkatakrishnan et al., 2013).
The second step has the last word, so its limits hold for the result.

repair and rebuild are different: they fill in what the photo does not have.
"""

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from veraz.fidelity import colour_correction
from veraz.generator import Generator
from veraz.jpeg import JpegConstraint
from veraz.noise import NoiseProfile, halve
from veraz.operators import ForwardModel
from veraz.priors import Prior

type Array = NDArray[np.float32]

DENOISE_LEVELS = 3
JPEG_ITERATIONS = 4
RESAMPLE_ITERATIONS = 6

# JPEG steps to noise level, from first to last iteration.
_JPEG_SIGMAS = (0.40, 0.20)
# Staying well inside the interval leaves room for rounding to 8 bits, and
# is closer to where the original values are.
_JPEG_HALF_WIDTH = 0.35
# An 8-bit input is known to within about one level.
_INPUT_SIGMA = 1 / 255
_ENLARGE_SIGMAS = (49 / 255, 2 / 255)
_SHARPEN_START = 20 / 255
_SHARPEN_SIGMA = 3 / 255
_HALO_MARGIN = 2 / 255
_DATA_WEIGHT = 0.23  # as in DPIR (Zhang et al., 2021)
_BORDER = 8

REPAIR_ITERATIONS = 20
_REPAIR_SIGMAS = (150 / 255, 4 / 255)
_REPAIR_MARGIN = 64


def to_tensor(image: Array, device: torch.device) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float().to(device)


def to_array(image: Tensor) -> Array:
    return image[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


def denoise(image: Array, noise: NoiseProfile, prior: Prior) -> Array:
    """Remove noise from the coarsest scale to the finest.

    Each scale receives the low frequencies already cleaned by the one
    below, so the prior only deals with the noise that lives at its scale.
    """
    sigmas = noise.per_level[:DENOISE_LEVELS]
    pyramid = [image]
    for _ in sigmas[1:]:
        pyramid.append(halve(pyramid[-1]))
    cleaned: Array | None = None
    for index in reversed(range(len(sigmas))):
        level = pyramid[index]
        if cleaned is not None:
            change = cleaned - pyramid[index + 1]
            size = (level.shape[1], level.shape[0])
            level = level + cv2.resize(change, size, interpolation=cv2.INTER_CUBIC)
        cleaned = to_array(prior.denoise(to_tensor(level, prior.device), sigmas[index]))
    assert cleaned is not None
    return cleaned


@torch.inference_mode()
def remove_jpeg_artifacts(image: Array, jpeg: JpegConstraint, prior: Prior) -> Array:
    """Smooth blocks and ringing using only the freedom that rounding left."""
    jpeg = jpeg.to(prior.device)
    x = to_tensor(image, prior.device)
    for fraction in np.linspace(*_JPEG_SIGMAS, JPEG_ITERATIONS):
        x = prior.denoise(x, float(fraction) * jpeg.strength)
        x = jpeg.project(x, _JPEG_HALF_WIDTH).clamp(0, 1)
    return to_array(x)


@torch.inference_mode()
def enlarge(image: Array, scale: int, prior: Prior) -> Array:
    """Invert the reduction by an integer factor."""
    model = ForwardModel(scale)
    y = F.pad(to_tensor(image, prior.device), (_BORDER,) * 4, mode="replicate")
    z = F.interpolate(y, scale_factor=scale, mode="bicubic")
    for sigma in np.geomspace(*_ENLARGE_SIGMAS, RESAMPLE_ITERATIONS):
        x = model.fit(y, z, _DATA_WEIGHT * (_INPUT_SIGMA / float(sigma)) ** 2)
        z = prior.denoise(x.clamp(0, 1), float(sigma))
    x = model.fit(y, z, 1e-3)
    border = _BORDER * scale
    return to_array(x[..., border:-border, border:-border].clamp(0, 1))


@torch.inference_mode()
def sharpen(image: Array, blur: float, prior: Prior) -> Array:
    """Undo a slight blur without creating halos.

    Nobody knows the exact blur of a real photo, and inverting the wrong one
    exactly fills it with ripples. So the input is only trusted up to
    _SHARPEN_SIGMA, and no pixel may leave the range that its neighbours had:
    edges get steeper, but never brighter or darker than their two sides.
    """
    model = ForwardModel(blur=blur)
    y = F.pad(to_tensor(image, prior.device), (_BORDER,) * 4, mode="replicate")
    z = y
    for sigma in np.geomspace(_SHARPEN_START, _SHARPEN_SIGMA, RESAMPLE_ITERATIONS):
        x = model.fit(y, z, _DATA_WEIGHT * (_SHARPEN_SIGMA / float(sigma)) ** 2)
        z = prior.denoise(x.clamp(0, 1), float(sigma))
    sharp = to_array(z[..., _BORDER:-_BORDER, _BORDER:-_BORDER])
    around = np.ones((3, 3), np.uint8)
    low, high = cv2.erode(image, around), cv2.dilate(image, around)
    return np.clip(np.clip(sharp, low - _HALO_MARGIN, high + _HALO_MARGIN), 0, 1).astype(np.float32)


@torch.inference_mode()
def reduction_error(image: Array, enlarged: Array, model: ForwardModel) -> float:
    """RMS difference, in levels of 255, between the input and the result
    passed back through the forward model. Borders are left out."""
    cpu = torch.device("cpu")
    again = model(to_tensor(enlarged, cpu))
    difference = (again - to_tensor(image, cpu))[..., _BORDER:-_BORDER, _BORDER:-_BORDER]
    return float(difference.square().mean().sqrt() * 255)


def repair_box(mask: NDArray[np.bool_]) -> tuple[slice, slice]:
    """The part of the image that repair needs to look at."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return (
        slice(max(0, rows[0] - _REPAIR_MARGIN), rows[-1] + 1 + _REPAIR_MARGIN),
        slice(max(0, columns[0] - _REPAIR_MARGIN), columns[-1] + 1 + _REPAIR_MARGIN),
    )


def repair(image: Array, mask: NDArray[np.bool_], prior: Prior) -> Array:
    """Fill the marked pixels from what surrounds them; the rest stay as they are.

    The same scheme as the faithful restorations, with known and unknown
    pixels as the condition: the prior proposes, the known pixels are put back.
    """
    box = repair_box(mask)
    known, hole = image[box], mask[box]
    rounded = np.rint(known * 255).astype(np.uint8)
    guess = cv2.inpaint(rounded, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    x: Array = guess.astype(np.float32) / np.float32(255)
    for sigma in np.geomspace(*_REPAIR_SIGMAS, REPAIR_ITERATIONS):
        proposal = to_array(prior.denoise(to_tensor(x, prior.device), float(sigma)))
        x = np.where(hole[..., None], proposal, known)
    result = image.copy()
    result[box] = np.clip(x, 0, 1)
    return result


def working_size(height: int, width: int, strength: float) -> tuple[int, int]:
    return max(16, round(height / strength)), max(16, round(width / strength))


def rebuild(image: Array, strength: float, scale: int, generator: Generator) -> Array:
    """Redraw the photo with generated detail, keeping its colours.

    The generator draws detail of about its own pixel size. Reducing the
    photo first by strength makes it replace coarser detail too, which is
    what a blurred photo needs.
    """
    height, width = image.shape[:2]
    rows, columns = working_size(height, width, strength)
    reduced = image
    if (rows, columns) != (height, width):
        reduced = cv2.resize(image, (columns, rows), interpolation=cv2.INTER_AREA).astype(np.float32)
    drawn = generator(to_tensor(reduced, torch.device("cpu")))
    target = (width * scale, height * scale)
    shrinking = target[0] < drawn.shape[1]
    if target != (drawn.shape[1], drawn.shape[0]):
        method = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
        drawn = cv2.resize(drawn, target, interpolation=method).astype(np.uint8)
    result: Array = drawn.astype(np.float32) / np.float32(255)
    # At the original size, so that the wide blur stays cheap.
    correction = colour_correction(image, at_size(result, height, width))
    correction = cv2.resize(correction, target, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    corrected: Array = np.clip(result + correction, 0, 1)
    return corrected


def at_size(image: Array, height: int, width: int) -> Array:
    if image.shape[:2] == (height, width):
        return image
    shrinking = width < image.shape[1]
    method = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return np.clip(cv2.resize(image, (width, height), interpolation=method), 0, 1).astype(np.float32)
