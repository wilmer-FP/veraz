"""Finding faces and redrawing them with a network that only knows faces."""

import math
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from veraz.generator import Generator
from veraz.priors import best_device
from veraz.weights import installed_path, load_network

type Array = NDArray[np.float32]

_SIZE = 512
# Where eyes, nose and mouth corners go in the network's 512x512 input.
_LAYOUT = np.array(
    [[192.98, 239.95], [318.90, 240.19], [256.63, 314.02], [201.26, 371.41], [313.09, 371.15]],
    np.float32,
)
# The detector misses faces that are very large or very small for its input,
# so it looks at the photo at two sizes.
_DETECTION_SIDES = (640, 1600)
_SCORE = 0.7
_OVERLAP = 0.4
# Smaller than this between the eyes, in pixels, there is no face to restore,
# only one to make up.
_MIN_EYE_DISTANCE = 8
# A face larger than the network's output would lose resolution.
_MAX_REDUCTION = 1.5
# Light and shade broader than this, in face pixels, stay as in the photo.
_LIGHT_SCALE = 24.0

# The detector warns about every image.
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)


@dataclass(frozen=True)
class Face:
    box: NDArray[np.float32]  # left, top, width, height
    landmarks: NDArray[np.float32]  # 5 x 2: eyes, nose, mouth corners
    score: float

    @property
    def to_layout(self) -> NDArray[np.float64]:
        """2x3 matrix from photo pixels to the network's input."""
        matrix, _ = cv2.estimateAffinePartial2D(self.landmarks, _LAYOUT, method=cv2.LMEDS)
        return np.asarray(matrix, np.float64)

    @property
    def magnification(self) -> float:
        """Pixels of the network's input per photo pixel."""
        matrix = self.to_layout
        return math.hypot(matrix[0, 0], matrix[1, 0])


def _to_bgr(image: Array) -> NDArray[np.uint8]:
    return np.ascontiguousarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)[..., ::-1])


def find_faces(image: Array) -> list[Face]:
    """Faces large enough to be restored, the most certain first."""
    height, width = image.shape[:2]
    picture = _to_bgr(image)
    found: list[Face] = []
    for side in _DETECTION_SIDES:
        scale = min(1.0, side / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = cv2.resize(picture, size, interpolation=cv2.INTER_AREA) if scale < 1 else picture
        detector = cv2.FaceDetectorYN.create(str(installed_path("yunet")), "", size, _SCORE)
        _, rows = detector.detect(resized)
        for row in rows if rows is not None else []:
            values = np.asarray(row, np.float32)
            placed = (values[:14] / scale).astype(np.float32)
            found.append(Face(placed[:4], placed[4:].reshape(5, 2), float(values[14])))
        if scale == 1:
            break
    found.sort(key=lambda face: -face.score)
    kept: list[Face] = []
    for face in found:
        eyes = float(np.linalg.norm(face.landmarks[0] - face.landmarks[1]))
        if eyes >= _MIN_EYE_DISTANCE and all(_overlap(face.box, other.box) < _OVERLAP for other in kept):
            kept.append(face)
    return kept


def _overlap(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    shared = max(0.0, float(right - left)) * max(0.0, float(bottom - top))
    return shared / (float(a[2] * a[3] + b[2] * b[3]) - shared)


def _face_mask() -> Array:
    mask = np.zeros((_SIZE, _SIZE), np.float32)
    cv2.ellipse(mask, (256, 262), (160, 185), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (0, 0), 20).astype(np.float32)


_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


class FaceRestorer:
    """Redraws faces found in a photo onto an already rebuilt version of it."""

    def __init__(self, network: nn.Module, device: torch.device) -> None:
        self.device = device
        self._network = network.to(device)

    def usable(self, face: Face, strength: float) -> bool:
        return 1 / face.magnification <= max(_MAX_REDUCTION, strength)

    def redraw(self, photo: Array, canvas: Array, face: Face, scale: int, generator: Generator) -> Array:
        """canvas is scale times larger than photo, where the face was found."""
        aligned = self._align(photo, face)
        with torch.inference_mode():
            drawn = self._network(_to_tensor(aligned).to(self.device)).clamp(0, 1)
        restored = drawn[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

        # Only light and shade are taken: colours come from the photo.
        light = (restored - aligned) @ _LUMA
        light -= cv2.GaussianBlur(light, (0, 0), _LIGHT_SCALE)
        base = aligned + light[..., None]

        # When the canvas has more pixels than the face, draw the rest.
        density = scale / face.magnification
        factor = 1
        if density > 1.3:
            factor = generator.scale
            base = generator(_to_tensor(np.clip(base, 0, 1))).astype(np.float32) / np.float32(255)

        to_canvas = _canvas_matrix(face, scale, factor)
        return _paste(canvas, base, to_canvas, factor)

    @staticmethod
    def _align(photo: Array, face: Face) -> Array:
        matrix = face.to_layout
        shrink = face.magnification
        source = photo if shrink >= 1 else _soften(photo, 0.5 / shrink)
        aligned = cv2.warpAffine(
            source, matrix, (_SIZE, _SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
        )
        return np.clip(aligned, 0, 1).astype(np.float32)


def _to_tensor(image: Array) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(image, np.float32)).permute(2, 0, 1)[None]


def _soften(image: Array, sigma: float) -> Array:
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT).astype(np.float32)


def _canvas_matrix(face: Face, scale: int, factor: int) -> NDArray[np.float64]:
    """2x3 matrix from the drawn face to the canvas.

    Pixel centres are half a pixel in, which matters when sizes differ.
    """

    def scaling(by: float) -> NDArray[np.float64]:
        offset = (by - 1) / 2
        return np.array([[by, 0, offset], [0, by, offset], [0, 0, 1]], np.float64)

    to_photo = np.vstack([cv2.invertAffineTransform(face.to_layout), [0, 0, 1]])
    return np.asarray((scaling(scale) @ to_photo @ scaling(1 / factor))[:2], np.float64)


def _paste(canvas: Array, drawn: Array, matrix: NDArray[np.float64], factor: int) -> Array:
    height, width = canvas.shape[:2]
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float64) * _SIZE * factor
    spots = corners @ matrix[:, :2].T + matrix[:, 2]
    x0, y0 = np.maximum(np.floor(spots.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(spots.max(axis=0)).astype(int) + 1, (width, height))
    if x1 <= x0 or y1 <= y0:
        return canvas
    local = matrix - [[0, 0, x0], [0, 0, y0]]
    size = (int(x1 - x0), int(y1 - y0))
    reduction = 1 / math.hypot(matrix[0, 0], matrix[1, 0])
    if reduction > 1.2:
        drawn = _soften(drawn, 0.5 * math.sqrt(reduction**2 - 1))
    mask = cv2.resize(_face_mask(), drawn.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    face = cv2.warpAffine(drawn, local, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    weight = cv2.warpAffine(mask, local, size, flags=cv2.INTER_LINEAR)[..., None]
    result = canvas.copy()
    result[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - weight) + np.clip(face, 0, 1) * weight
    return result


def likeness(photo: Array, result: Array, face: Face, scale: int) -> float:
    """How much the face in result still looks like the one in photo.

    Cosine similarity of the features of a face recognition network, which
    considers two photos to be of the same person above 0.36.
    """
    recognizer = cv2.FaceRecognizerSF.create(str(installed_path("sface")), "")
    row = np.concatenate([face.box, face.landmarks.ravel(), [face.score]]).astype(np.float32)
    enlarged = row.copy()
    enlarged[:14] *= scale
    features = [
        recognizer.feature(recognizer.alignCrop(_to_bgr(image), where[None])).copy()
        for image, where in ((photo, row), (result, enlarged))
    ]
    return float(recognizer.match(features[0], features[1], cv2.FaceRecognizerSF_FR_COSINE))


@cache
def get_face_restorer() -> FaceRestorer:
    return FaceRestorer(load_network("gfpgan"), best_device())
