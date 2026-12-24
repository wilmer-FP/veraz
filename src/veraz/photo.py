"""Reading and writing photos without losing what they carry."""

import io
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, PngImagePlugin, UnidentifiedImageError

from veraz.jpeg import JpegConstraint

type Array = NDArray[np.float32]

MAX_PIXELS = 50_000_000
MIN_SIDE = 64
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class UnsupportedImage(ValueError):
    """The file cannot be restored; the message says why."""


@dataclass(frozen=True)
class Photo:
    pixels: Array  # height x width x 3, in [0, 1], encoded as in the file
    alpha: Array | None = None
    icc_profile: bytes | None = None
    orientation: int = 1  # EXIF orientation; pixels are stored unrotated
    jpeg: JpegConstraint | None = None

    @property
    def grayscale(self) -> bool:
        return bool(np.ptp(self.pixels, axis=2).max() == 0)

    def with_pixels(self, pixels: Array) -> "Photo":
        alpha = self.alpha
        height, width = pixels.shape[:2]
        if alpha is not None and alpha.shape != (height, width):
            resized = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_CUBIC)
            alpha = np.clip(resized, 0, 1).astype(np.float32)
        return replace(self, pixels=pixels, alpha=alpha, jpeg=None)


def read_photo(data: bytes) -> Photo:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.mode.startswith(("I", "F")):
                raise UnsupportedImage("las imágenes de 16 o 32 bits por canal aún no se admiten")
            if image.mode == "CMYK":
                raise UnsupportedImage("las imágenes CMYK no se admiten; conviértela antes a RGB")
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            rgba = image.convert("RGBA" if has_alpha else "RGB")
            icc_profile = image.info.get("icc_profile")
            orientation = image.getexif().get(0x0112, 1)
            is_jpeg = image.format == "JPEG"
    except Image.DecompressionBombError:
        raise UnsupportedImage(f"la imagen supera los {MAX_PIXELS // 1_000_000} megapíxeles") from None
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise UnsupportedImage("el archivo no es una imagen válida o está dañado") from error
    if min(rgba.size) < MIN_SIDE:
        raise UnsupportedImage(f"la imagen es demasiado pequeña: hacen falta {MIN_SIDE} píxeles por lado")
    values = from_bytes(np.asarray(rgba, np.uint8))
    return Photo(
        pixels=np.ascontiguousarray(values[..., :3]),
        alpha=values[..., 3] if has_alpha else None,
        icc_profile=icc_profile,
        orientation=orientation,
        jpeg=JpegConstraint.from_bytes(data) if is_jpeg else None,
    )


def to_bytes(values: Array) -> NDArray[np.uint8]:
    return np.clip(np.rint(values * 255), 0, 255).astype(np.uint8)


def from_bytes(values: NDArray[np.uint8]) -> Array:
    return (values / np.float32(255)).astype(np.float32)


# How to take an upright image back to the orientation stored in the file.
_TO_STORED = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def read_mask(data: bytes, photo: Photo) -> NDArray[np.bool_]:
    """Read a mask drawn over the upright photo: marked where it is opaque and light."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            marked = np.asarray(image.convert("LA"), np.uint8).min(axis=2) >= 128
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise UnsupportedImage("la marca de los daños no es una imagen válida") from error
    if photo.orientation in _TO_STORED:
        marked = np.asarray(Image.fromarray(marked).transpose(_TO_STORED[photo.orientation]))
    if marked.shape != photo.pixels.shape[:2]:
        raise UnsupportedImage("la marca de los daños no tiene el tamaño de la foto")
    return marked


def write_png(photo: Photo, note: str = "") -> bytes:
    """Encode as PNG, upright, with the original colour profile.

    note is stored inside the file, as its comment.
    """
    pixels = to_bytes(photo.pixels)
    if photo.alpha is not None:
        pixels = np.dstack([pixels, to_bytes(photo.alpha)])
    image = Image.fromarray(pixels)
    if photo.orientation != 1:
        exif = image.getexif()
        exif[0x0112] = photo.orientation
        image.info["exif"] = exif.tobytes()
        image = ImageOps.exif_transpose(image)
    out = io.BytesIO()
    # The EXIF block (camera, place, date) is left out on purpose.
    comment = PngImagePlugin.PngInfo()
    if note:
        comment.add_itxt("Comment", note)
    image.save(out, "PNG", icc_profile=photo.icc_profile, compress_level=4, exif=b"", pnginfo=comment)
    return out.getvalue()
