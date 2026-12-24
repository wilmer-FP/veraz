"""From a file to a restored photo with its report."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

from veraz import fidelity
from veraz.faces import find_faces, get_face_restorer, likeness
from veraz.fidelity import Check
from veraz.generator import Generator, get_generator
from veraz.noise import NoiseProfile, estimate_noise
from veraz.operators import ForwardModel
from veraz.photo import Photo, from_bytes, to_bytes
from veraz.priors import Prior, best_device, get_prior, ignore_work
from veraz.restore import (
    DENOISE_LEVELS,
    JPEG_ITERATIONS,
    REPAIR_ITERATIONS,
    RESAMPLE_ITERATIONS,
    at_size,
    denoise,
    enlarge,
    rebuild,
    reduction_error,
    remove_jpeg_artifacts,
    repair,
    repair_box,
    sharpen,
    working_size,
)
from veraz.weights import FACE_MODELS, is_installed

type Array = NDArray[np.float32]
type Mask = NDArray[np.bool_]
type Engine = Literal["auto", "drunet", "ffdnet", "tv"]
type Degradation = Literal["noise", "jpeg", "none"]

# Below these levels there is nothing worth correcting. Clean photos from the
# Kodak set measure about 1/255 of noise.
_NOISE_THRESHOLD = 1.8 / 255
_JPEG_THRESHOLD = 5.0 / 255
# JPEG erases noise weaker than about a quarter of its step; if the noise
# measured is not above that, the steps are the bigger problem.
_JPEG_DOMINATES = 4.0
# JPEG flattens part of the noise that the estimate relies on.
_JPEG_NOISE_GAIN = 1.3
# The networks expect independent noise in each channel. In a black and white
# photo it is the same in all three, which makes it look stronger.
_GRAY_NOISE_GAIN = 1.5
# With more than this, what was removed follows the shapes of the picture.
# Blurring a noisy photo scores about 0.8.
_STRUCTURE_LIMIT = 0.7
_BLUR_ERROR_LIMIT = 4.0
# Relative time per pixel; FFDNet is 1.
_DRUNET_COST = 10
_GENERATOR_COST = 80
_FACE_WORK = 1_200_000  # one face, in pixels of FFDNet
# The generator's output, 16 times larger, has to fit in memory.
_MAX_REBUILD_PIXELS = 25_000_000
# In pixels of the generator's input: anything larger must survive.
_SHAPE_SCALE = 2.0
_SHAPE_LIMIT = 4.0
# Faces that could be told apart in the damaged photo score 0.9 or more after
# being redrawn, and smudges about 0.65.
_LIKENESS_LIMIT = 0.75
_LARGE_FOR_CPU = 1_500_000
MAX_OUTPUT_PIXELS = 100_000_000
MAX_NOISE = 40


@dataclass(frozen=True)
class Options:
    """What to do. noise is the level to remove, in levels of 255; None means
    the measured one, and only if it is clearly visible."""

    noise: float | None = None
    jpeg: bool = True
    # 0 keeps to the file. From 1 to 4, a generative network redraws the
    # photo: 1 replaces only the finest detail and 4 the coarsest.
    rebuild: float = 0.0
    invented: float = 1.0  # share of the generated detail that is kept
    faces: bool = True  # when rebuilding, redraw faces with their own network
    scale: int = 1
    blur: float = 0.0
    engine: Engine = "auto"

    def __post_init__(self) -> None:
        if self.noise is not None and not 0 <= self.noise <= MAX_NOISE:
            raise ValueError(f"el ruido debe estar entre 0 y {MAX_NOISE} niveles")
        if self.scale not in (1, 2, 4):
            raise ValueError("la ampliación debe ser 1, 2 o 4")
        if self.rebuild and not 1 <= self.rebuild <= 4:
            raise ValueError("la fuerza de la reconstrucción debe ser 0 o estar entre 1 y 4")
        if not 0 <= self.invented <= 1:
            raise ValueError("el detalle generado debe estar entre 0 y 1")
        if self.blur and not 0.3 <= self.blur <= 2:
            raise ValueError("el desenfoque debe ser 0 o estar entre 0.3 y 2 píxeles")


@dataclass(frozen=True)
class Analysis:
    noise: NoiseProfile
    jpeg_step: float  # in [0, 1]; 0 when the file is not a JPEG
    degradation: Degradation


@dataclass(frozen=True)
class Restoration:
    before: Photo
    after: Photo
    difference: Array  # what was removed or, when rebuilding, what was made up
    analysis: Analysis
    engine: str
    steps: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    generated: bool = False  # part of the detail does not come from the file

    @property
    def changed(self) -> bool:
        return bool(self.steps)


def analyse(photo: Photo) -> Analysis:
    noise = estimate_noise(photo.pixels)
    step = photo.jpeg.strength if photo.jpeg else 0.0
    kind: Degradation = "none"
    if step >= _JPEG_THRESHOLD and step >= _JPEG_DOMINATES * noise.visible:
        kind = "jpeg"
    elif noise.visible >= _NOISE_THRESHOLD:
        kind = "noise"
    return Analysis(noise, step, kind)


def noise_to_remove(analysis: Analysis, requested: float | None) -> NoiseProfile | None:
    measured = analysis.noise
    if requested is None:
        return measured if analysis.degradation == "noise" else None
    if requested == 0:
        return None
    # Asking for clearly more than was measured means that the estimate missed
    # noise, most likely the coarse kind that the camera left.
    close = requested / 255 <= 1.25 * measured.total
    return measured.with_total(requested / 255, trust_shape=close)


def choose_engine(requested: Engine, pixels: int) -> str:
    if requested != "auto":
        return requested
    slow = best_device().type == "cpu" and pixels > _LARGE_FOR_CPU
    order = ("ffdnet", "drunet") if slow else ("drunet", "ffdnet")
    return next((name for name in order if is_installed(name)), "tv")


def restore(
    photo: Photo,
    options: Options,
    mask: Mask | None = None,
    on_progress: Callable[[float], None] = lambda _: None,
) -> Restoration:
    """Restore a photo. mask marks damage to fill in, such as cracks.

    on_progress may raise to stop the work.
    """
    pixels = photo.pixels
    height, width = pixels.shape[:2]
    if height * width * options.scale**2 > MAX_OUTPUT_PIXELS:
        raise ValueError(f"el resultado superaría los {MAX_OUTPUT_PIXELS // 1_000_000} megapíxeles")
    rows, columns = working_size(height, width, options.rebuild or 1)
    if options.rebuild and rows * columns > _MAX_REBUILD_PIXELS:
        raise ValueError("la foto es demasiado grande para esa fuerza; elige una mayor")

    analysis = analyse(photo)
    engine = choose_engine(options.engine, height * width)
    prior = get_prior(engine)
    # Enlarging asks far more of the prior in time than in quality: the
    # small network scores within 0.1 dB of the large one.
    fast = get_prior("ffdnet" if engine == "drunet" and is_installed("ffdnet") else engine)
    generator = get_generator() if options.rebuild else None

    damaged = mask is not None and bool(mask.any())
    # The generator already deals with noise and blocks, and draws better
    # texture from the untouched photo: clean it first only if asked to.
    noise = None if generator and options.noise is None else noise_to_remove(analysis, options.noise)
    fix_jpeg = options.jpeg and analysis.degradation == "jpeg" and not generator and not damaged

    cost = _DRUNET_COST if engine == "drunet" else 1
    area = height * width
    work = 0.0
    if mask is not None and damaged:
        box = mask[repair_box(mask)]
        work += cost * REPAIR_ITERATIONS * box.size
    if fix_jpeg:
        work += cost * JPEG_ITERATIONS * area
    if noise:
        work += cost * sum(0.25**level for level in range(DENOISE_LEVELS)) * area
    faces = generator is not None and options.faces and all(map(is_installed, FACE_MODELS))
    if generator:
        work += _GENERATOR_COST * rows * columns
        work += _FACE_WORK * (len(find_faces(pixels)) if faces else 0)
    else:
        work += RESAMPLE_ITERATIONS * area * (bool(options.blur) + options.scale**2 * (options.scale > 1))
    tracker = _Tracker(work, on_progress)

    steps: list[str] = []
    checks: list[Check] = []
    result = pixels
    try:
        prior.on_work = lambda amount: tracker.add(amount * cost)
        if mask is not None and damaged:
            result = repair(result, mask, prior)
            steps.append("Daños rellenados")
        if fix_jpeg:
            result = _fix_jpeg(photo, prior, steps, checks)
        if noise:
            result = _fix_noise(photo, result, noise, prior, steps, checks)
        difference = pixels - result
        if generator:
            generator.on_work = lambda amount: tracker.add(amount * _GENERATOR_COST)
            result, difference = _rebuild(photo, result, options, faces, generator, steps, checks)
        else:
            fast.on_work = tracker.add
            if options.blur:
                result = _fix_blur(result, options.blur, fast, steps, checks)
            if options.scale > 1:
                result = _enlarge(result, options.scale, fast, steps, checks)
    finally:
        prior.on_work = fast.on_work = ignore_work
        if generator:
            generator.on_work = ignore_work
        if prior.device.type == "cuda":
            torch.cuda.empty_cache()
    if not np.isfinite(result).all():
        raise RuntimeError("el resultado contiene valores no válidos")
    after = photo.with_pixels(result) if steps else photo
    generated = damaged or generator is not None
    return Restoration(photo, after, difference, analysis, engine, steps, checks, generated)


def _number(value: float, decimals: int) -> str:
    """Format for the report, which is in Spanish."""
    return f"{value:.{decimals}f}".replace(".", ",")


class _Tracker:
    def __init__(self, total: float, report: Callable[[float], None]) -> None:
        self._total = max(total, 1.0)
        self._done = 0.0
        self._report = report
        report(0.0)

    def add(self, amount: float) -> None:
        self._done += amount
        self._report(min(self._done / self._total, 0.99))


def _fix_jpeg(photo: Photo, prior: Prior, steps: list[str], checks: list[Check]) -> Array:
    assert photo.jpeg is not None
    after = remove_jpeg_artifacts(photo.pixels, photo.jpeg, prior)
    steps.append("Artefactos JPEG reducidos")
    checks += [_jpeg_check(photo, after), _colour_check(photo.pixels, after, 5.0)]
    return after


def _fix_noise(
    photo: Photo, before: Array, noise: NoiseProfile, prior: Prior, steps: list[str], checks: list[Check]
) -> Array:
    gain = _GRAY_NOISE_GAIN if photo.grayscale else _JPEG_NOISE_GAIN if photo.jpeg else 1.0
    after = denoise(before, noise.scaled(gain), prior)
    after = fidelity.keep_colour(before, after)
    if photo.grayscale:
        after = np.repeat(after.mean(axis=2, keepdims=True), 3, axis=2)
    after, limited = fidelity.limit_residual(before, after, noise.total)
    after = np.clip(after, 0, 1)
    steps.append("Ruido reducido")
    checks += [
        _noise_check(before, after, noise.total, limited),
        _structure_check(before, after),
        _colour_check(before, after, 3.0),
    ]
    return after


def _fix_blur(image: Array, blur: float, prior: Prior, steps: list[str], checks: list[Check]) -> Array:
    after = sharpen(image, blur, prior)
    steps.append("Más nitidez")
    halos = fidelity.overshoot(image, after)
    checks.append(
        Check(
            "Sin halos",
            halos < 0.001,
            f"{_number(halos * 100, 1)} %",
            "Píxeles más claros u oscuros que todo su entorno en el original.",
        )
    )
    error = reduction_error(image, from_bytes(to_bytes(after)), ForwardModel(blur=blur))
    checks.append(
        Check(
            "La nitidez es creíble",
            error < _BLUR_ERROR_LIMIT,
            f"{_number(error, 1)} niveles",
            "Diferencia con el original al volver a desenfocar el resultado. Si es alta, la foto "
            "no estaba tan desenfocada: baja la nitidez.",
        )
    )
    return after


def _enlarge(image: Array, scale: int, prior: Prior, steps: list[str], checks: list[Check]) -> Array:
    after = enlarge(image, scale, prior)
    steps.append(f"Ampliada ×{scale}")
    error = reduction_error(image, from_bytes(to_bytes(after)), ForwardModel(scale))
    checks.append(
        Check(
            "Al reducirla vuelve la original",
            error < 1.0,
            f"{_number(error, 2)} niveles",
            "Diferencia media, de 255 niveles, al reducir el resultado a su tamaño inicial.",
        )
    )
    return after


def _rebuild(
    photo: Photo,
    image: Array,
    options: Options,
    redraw_faces: bool,
    generator: Generator,
    steps: list[str],
    checks: list[Check],
) -> tuple[Array, Array]:
    """The rebuilt photo, and what of it was made up."""
    height, width = image.shape[:2]
    drawn = rebuild(image, options.rebuild, options.scale, generator)
    faces = []
    if redraw_faces:
        restorer = get_face_restorer()
        faces = [face for face in find_faces(image) if restorer.usable(face, options.rebuild)]
        for face in faces:
            drawn = restorer.redraw(image, drawn, face, options.scale, generator)
            generator.on_work(_FACE_WORK / _GENERATOR_COST)
    if photo.grayscale:
        drawn = np.repeat(drawn.mean(axis=2, keepdims=True), 3, axis=2)
    plain = at_size(image, height * options.scale, width * options.scale)
    invented = options.invented * (drawn - plain)
    after = np.clip(plain + invented, 0, 1)
    steps.append("Reconstruida con detalle generado")
    if faces:
        steps.append("Una cara redibujada" if len(faces) == 1 else f"{len(faces)} caras redibujadas")
    if options.scale > 1:
        steps.append(f"Ampliada ×{options.scale}")
    small = at_size(after, height, width)
    shapes = fidelity.coarse_difference(image, small, _SHAPE_SCALE * options.rebuild)
    checks += [
        _colour_check(image, small, 3.0),
        Check(
            "Conserva las formas",
            shapes < _SHAPE_LIMIT,
            f"{_number(shapes, 1)} niveles",
            "Diferencia con el original sin contar el detalle fino, que es el que se genera.",
        ),
    ]
    if faces:
        alike = min(likeness(image, after, face, options.scale) for face in faces)
        checks.append(
            Check(
                "Las caras se siguen pareciendo",
                alike >= _LIKENESS_LIMIT,
                f"{_number(alike, 2)} de 1",
                "Parecido con la foto según una red de reconocimiento; la cara menos parecida. "
                "Si es bajo, la cara era muy pequeña o borrosa y el resultado puede ser otra persona.",
            )
        )
    return after, invented


def _noise_check(before: Array, after: Array, allowed: float, limited: float) -> Check:
    removed = float(np.sqrt(np.square(before - after).mean()))
    return Check(
        "Quitó menos que el nivel de ruido",
        removed <= allowed * 1.05,
        f"{_number(removed * 255, 1)} de {_number(allowed * 255, 1)}",
        f"Cambio medio frente al ruido medido o elegido, en niveles de 255. "
        f"En el {limited * 100:.0f} % de la imagen se devolvió parte de lo quitado: "
        "el ruido no la explicaba.",
    )


def _structure_check(before: Array, after: Array) -> Check:
    score = fidelity.structure_in_residual(before, after)
    return Check(
        "Lo quitado no sigue los contornos",
        score < _STRUCTURE_LIMIT,
        f"{_number(score, 2)} de 1",
        "0: se quitó ruido puro. Cerca de 1: se fue detalle con el ruido. Revisa la vista «Lo quitado».",
    )


def _colour_check(before: Array, after: Array, limit: float) -> Check:
    shift = fidelity.colour_shift(before, after)
    return Check(
        "Conserva el color",
        shift < limit,
        f"{_number(shift, 1)} niveles",
        "Mayor cambio del color medio de una zona, de 255 niveles.",
    )


def _jpeg_check(photo: Photo, after: Array) -> Check:
    assert photo.jpeg is not None
    rounded = torch.from_numpy(from_bytes(to_bytes(after))).permute(2, 0, 1)[None]
    inside = float((photo.jpeg.violation(rounded) <= 0.5).float().mean())
    return Check(
        "Compatible con el archivo JPEG",
        inside > 0.995,
        f"{_number(inside * 100, 2)} %",
        "Datos del JPEG que darían el mismo valor al volver a comprimir el resultado.",
    )
