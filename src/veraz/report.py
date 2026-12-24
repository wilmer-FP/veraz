"""The images and figures that accompany a result."""

from typing import Any

import numpy as np

from veraz.photo import Photo, write_png
from veraz.pipeline import Analysis, Restoration
from veraz.restore import at_size

# Changes are usually a few levels strong: too faint to see as they are.
_REMOVED_GAIN = 6
_GENERATED_GAIN = 3
_GENERATED_NOTE = (
    "Parte del detalle de esta imagen fue generado por una red neuronal (Veraz). "
    "No procede de la foto original."
)


def difference_gain(restoration: Restoration) -> int:
    return _GENERATED_GAIN if restoration.generated else _REMOVED_GAIN


def result_png(restoration: Restoration) -> bytes:
    """The result. If detail was made up, the file says so."""
    return write_png(restoration.after, _GENERATED_NOTE if restoration.generated else "")


def difference_png(restoration: Restoration) -> bytes:
    """What was removed or made up, amplified around mid gray."""
    pixels = np.clip(0.5 + difference_gain(restoration) * restoration.difference, 0, 1).astype(np.float32)
    height, width = restoration.after.pixels.shape[:2]
    return write_png(Photo(at_size(pixels, height, width), orientation=restoration.before.orientation))


def describe_analysis(analysis: Analysis) -> dict[str, Any]:
    return {
        "degradation": analysis.degradation,
        "noise": round(analysis.noise.total * 255, 1),
        "noise_per_scale": [round(level * 255, 2) for level in analysis.noise.levels],
        "jpeg_step": round(analysis.jpeg_step * 255, 1),
    }


def describe(restoration: Restoration) -> dict[str, Any]:
    height, width = restoration.after.pixels.shape[:2]
    return {
        "changed": restoration.changed,
        "generated": restoration.generated,
        "engine": restoration.engine,
        "width": width,
        "height": height,
        "steps": restoration.steps,
        "difference": round(float(np.abs(restoration.difference).mean()) * 255, 1),
        "difference_gain": difference_gain(restoration),
        "analysis": describe_analysis(restoration.analysis),
        "checks": [
            {"name": c.name, "passed": c.passed, "value": c.value, "detail": c.detail}
            for c in restoration.checks
        ],
    }
