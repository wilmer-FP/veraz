import io
import os

import numpy as np
import pytest
from PIL import Image

from veraz.weights import is_installed


def needs(*models: str) -> pytest.MarkDecorator:
    """Skip without the models, unless VERAZ_REQUIRE_MODELS=1, so that CI cannot pass by skipping."""
    missing = [name for name in models if not is_installed(name)]
    required = os.environ.get("VERAZ_REQUIRE_MODELS") == "1"
    return pytest.mark.skipif(bool(missing) and not required, reason=f"not downloaded: {', '.join(missing)}")


def smooth_scene(height: int = 256, width: int = 320) -> np.ndarray:
    """A scene with flat areas, a gradient, hard edges and fine lines."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack([0.35 + 0.3 * x / width, 0.45 + 0.2 * y / height, np.full_like(x, 0.5)], axis=2)
    image[40:120, 60:140] = (0.75, 0.3, 0.25)
    image[(x - 230) ** 2 + (y - 90) ** 2 < 45**2] = (0.2, 0.35, 0.65)
    image[170:230:6, 30:290] = 0.15
    return image.astype(np.float32)


def add_noise(image: np.ndarray, level: float, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, level / 255, image.shape)
    return np.clip(image + noise, 0, 1).astype(np.float32)


def encode(image: np.ndarray, kind: str = "PNG", **options: object) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(out, kind, **options)
    return out.getvalue()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(-10 * np.log10(np.square(a - b).mean()))


@pytest.fixture
def scene() -> np.ndarray:
    return smooth_scene()
