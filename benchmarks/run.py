"""Measure every restoration on photos with a known clean version.

    python benchmarks/run.py FOLDER_WITH_PNG_PHOTOS [--every 3] [--engines tv ffdnet drunet]

Degrades each photo in a known way, restores it with the default options
and prints PSNR and SSIM against the clean photo, as Markdown.
"""

import argparse
import io
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from veraz.operators import ForwardModel
from veraz.photo import from_bytes, read_photo, to_bytes
from veraz.pipeline import Options, restore
from veraz.priors import best_device
from veraz.restore import to_tensor


def linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def encoded(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def through_a_camera(clean: np.ndarray, shot: float, read: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Photon and read noise on a Bayer sensor, then demosaicing and gamma.

    Returns the photo without and with noise: demosaicing alone also changes
    the image, and that is not what is being measured.
    """
    light = linear(clean.astype(np.float64))
    sensor = np.empty(light.shape[:2])
    for (row, column), channel in {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}.items():
        sensor[row::2, column::2] = light[row::2, column::2, channel]
    noise = np.random.default_rng(seed).normal(0, 1, sensor.shape) * np.sqrt(shot * sensor + read**2)

    def develop(raw: np.ndarray) -> np.ndarray:
        raw16 = np.rint(np.clip(raw, 0, 1) * 65535).astype(np.uint16)
        return encoded(cv2.cvtColor(raw16, cv2.COLOR_BayerRGGB2RGB) / 65535).astype(np.float32)

    return develop(sensor), develop(sensor + noise)


def save(image: np.ndarray, **jpeg: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(to_bytes(image)).save(out, "JPEG" if jpeg else "PNG", **jpeg)
    return out.getvalue()


def reduced(clean: np.ndarray, scale: int, blur: float) -> np.ndarray:
    model = ForwardModel(scale, blur)
    pad = 8 * scale
    padded = np.pad(clean, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    result = model(to_tensor(padded, best_device()))[0].permute(1, 2, 0).cpu().numpy()
    if blur:  # no real photo is free of grain, and sharpening amplifies it
        result = result + np.random.default_rng(0).normal(0, 1.5 / 255, result.shape)
    return np.clip(result[8:-8, 8:-8], 0, 1)


type Case = Callable[[np.ndarray, int], tuple[np.ndarray, bytes]]


def white(level: float) -> Case:
    def degrade(clean: np.ndarray, seed: int) -> tuple[np.ndarray, bytes]:
        return clean, save(clean + np.random.default_rng(seed).normal(0, level / 255, clean.shape))

    return degrade


def camera(amount: float, **jpeg: int) -> Case:
    def degrade(clean: np.ndarray, seed: int) -> tuple[np.ndarray, bytes]:
        reference, noisy = through_a_camera(clean, amount, amount, seed)
        return reference, save(noisy, **jpeg)

    return degrade


CLEANING: dict[str, Case] = {
    "White noise, 15/255": white(15),
    "Camera noise, moderate": camera(0.002),
    "Camera noise, strong": camera(0.006),
    "Camera noise, strong, saved as JPEG 92": camera(0.006, quality=92, subsampling=2),
    "JPEG 20": lambda clean, _: (clean, save(clean, quality=20, subsampling=2)),
    "JPEG 50": lambda clean, _: (clean, save(clean, quality=50, subsampling=2)),
}
RESAMPLING: dict[str, Options] = {
    "Enlarge x2": Options(noise=0, scale=2),
    "Enlarge x4": Options(noise=0, scale=4),
    "Blur of 1 px and light grain": Options(noise=0, blur=1.0),
}


def score(reference: np.ndarray, image: np.ndarray) -> tuple[float, float]:
    ssim = structural_similarity(
        reference,
        image,
        channel_axis=2,
        data_range=1,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    return peak_signal_noise_ratio(reference, image, data_range=1), ssim


def cell(scores: list[tuple[float, float]]) -> str:
    psnr, ssim = np.mean(scores, axis=0)
    return f"{psnr:.2f} / {ssim:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--every", type=int, default=1, help="use one photo out of N")
    parser.add_argument("--engines", nargs="+", default=["tv", "ffdnet", "drunet"])
    arguments = parser.parse_args()
    files = sorted(arguments.photos.glob("*.png"))[:: arguments.every]
    photos = [from_bytes(np.asarray(Image.open(file).convert("RGB"))) for file in files]
    print(f"{len(photos)} photos: {', '.join(file.stem for file in files)}. Device: {best_device()}.\n")

    print("| Cleaning | Input | " + " | ".join(arguments.engines) + " |")
    print("|---|" + "---|" * (len(arguments.engines) + 1))
    seconds = dict.fromkeys(arguments.engines, 0.0)
    for name, degrade in CLEANING.items():
        before: list[tuple[float, float]] = []
        after: dict[str, list[tuple[float, float]]] = {engine: [] for engine in arguments.engines}
        for seed, clean in enumerate(photos):
            reference, data = degrade(clean, seed)
            photo = read_photo(data)
            before.append(score(reference, photo.pixels))
            for engine in arguments.engines:
                started = time.perf_counter()
                result = restore(photo, Options(engine=engine))
                seconds[engine] += time.perf_counter() - started
                after[engine].append(score(reference, result.after.pixels))
        print(f"| {name} | {cell(before)} | " + " | ".join(cell(s) for s in after.values()) + " |", flush=True)

    engines = [engine for engine in arguments.engines if engine != "drunet"]
    print("\n| Size and sharpness | Bicubic / input | " + " | ".join(engines) + " |")
    print("|---|" + "---|" * (len(engines) + 1))
    for name, options in RESAMPLING.items():
        before, after = [], {engine: [] for engine in engines}
        for clean in photos:
            height, width = (n // 4 * 4 for n in clean.shape[:2])
            clean = clean[:height, :width]
            small = read_photo(save(reduced(clean, options.scale, options.blur)))
            baseline = cv2.resize(small.pixels, (width, height), interpolation=cv2.INTER_CUBIC)
            before.append(score(clean, np.clip(baseline, 0, 1)))
            for engine in engines:
                result = restore(small, replace(options, engine=engine))
                after[engine].append(score(clean, result.after.pixels))
        print(f"| {name} | {cell(before)} | " + " | ".join(cell(s) for s in after.values()) + " |", flush=True)

    megapixels = sum(photo.shape[0] * photo.shape[1] for photo in photos) * len(CLEANING) / 1e6
    print("\nCleaning time per megapixel: ", end="")
    print(", ".join(f"{engine} {total / megapixels:.1f} s" for engine, total in seconds.items()) + ".")


if __name__ == "__main__":
    main()
