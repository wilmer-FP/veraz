"""What a JPEG file really says about the picture.

A JPEG does not store pixels: it stores 8x8 cosine coefficients rounded to
multiples of a step. Each stored value therefore admits an interval of
originals. JpegConstraint moves an image to the nearest one that falls
inside every interval, so the result never contradicts the file.
"""

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import jpeglib
import torch
from torch import Tensor
from torch.nn import functional as F

_TO_YCC = torch.tensor(
    [[0.299, 0.587, 0.114], [-0.168735892, -0.331264108, 0.5], [0.5, -0.418687589, -0.081312411]]
)
_TO_RGB = torch.linalg.inv(_TO_YCC)


def _dct_matrix() -> Tensor:
    k = torch.arange(8.0)
    matrix = torch.cos((2 * k[None] + 1) * k[:, None] * math.pi / 16) / 2
    matrix[0] /= math.sqrt(2)
    return matrix


_DCT = _dct_matrix()


@dataclass(frozen=True)
class _Component:
    coefficients: Tensor  # rows x columns x 8 x 8, dequantised, in pixel units
    steps: Tensor  # 8 x 8
    reduce_y: int
    reduce_x: int


@dataclass(frozen=True)
class JpegConstraint:
    components: tuple[_Component, ...]
    height: int
    width: int

    @classmethod
    def from_bytes(cls, data: bytes) -> "JpegConstraint | None":
        """Read the coefficients; None if the colour layout is not supported."""
        with tempfile.TemporaryDirectory(prefix="veraz-") as folder:
            path = Path(folder) / "input.jpg"  # jpeglib only reads files
            path.write_bytes(data)
            jpeg = jpeglib.read_dct(str(path))
            planes = [jpeg.Y] if jpeg.num_components == 1 else [jpeg.Y, jpeg.Cb, jpeg.Cr]
            if jpeg.num_components not in (1, 3):
                return None
            factors = [tuple(int(f) for f in pair) for pair in jpeg.samp_factor][: len(planes)]
            tables = [torch.from_numpy(jpeg.get_component_qt(i).astype("float32")) for i in range(len(planes))]
            blocks = [torch.from_numpy(plane.astype("float32")) for plane in planes]
            height, width = int(jpeg.height), int(jpeg.width)
        max_v, max_h = max(f[0] for f in factors), max(f[1] for f in factors)
        if any(max_v % v or max_h % h for v, h in factors):
            return None
        return cls(
            tuple(
                _Component(block * table / 255, table / 255, max_v // v, max_h // h)
                for block, table, (v, h) in zip(blocks, tables, factors, strict=True)
            ),
            height,
            width,
        )

    @property
    def grayscale(self) -> bool:
        return len(self.components) == 1

    @property
    def strength(self) -> float:
        """Mean luminance step over the lowest 4x4 frequencies, in [0, 1] units."""
        return float(self.components[0].steps[:4, :4].mean())

    def to(self, device: torch.device) -> "JpegConstraint":
        return JpegConstraint(
            tuple(
                _Component(c.coefficients.to(device), c.steps.to(device), c.reduce_y, c.reduce_x)
                for c in self.components
            ),
            self.height,
            self.width,
        )

    def project(self, image: Tensor, half_width: float = 0.5) -> Tensor:
        """Nearest image whose coefficients lie within half_width steps of the file's."""
        planes = self._split(image)
        moved = []
        for plane, component in zip(planes, self.components, strict=True):
            reduced, blocks = self._analyse(plane, component)
            radius = component.steps * half_width
            target = torch.clamp(blocks, component.coefficients - radius, component.coefficients + radius)
            change = _from_blocks(_DCT.to(blocks).T @ (target - blocks) @ _DCT.to(blocks))
            change = change[..., : reduced.shape[-2], : reduced.shape[-1]]
            # Averaging n pixels and repeating the average are inverse up to
            # scale, so repeating the change is the exact projection.
            change = change.repeat_interleave(component.reduce_y, -2).repeat_interleave(component.reduce_x, -1)
            moved.append(plane + change[..., : plane.shape[-2], : plane.shape[-1]])
        return self._join(moved)

    def violation(self, image: Tensor) -> Tensor:
        """Distance of every coefficient to the file's value, in steps."""
        ratios = []
        for plane, component in zip(self._split(image), self.components, strict=True):
            _, blocks = self._analyse(plane, component)
            ratios.append(((blocks - component.coefficients).abs() / component.steps).flatten())
        return torch.cat(ratios)

    def _split(self, image: Tensor) -> list[Tensor]:
        if self.grayscale:
            return [image.mean(dim=1, keepdim=True) - 128 / 255]
        ycc = torch.einsum("rc,bchw->brhw", _TO_YCC.to(image), image)
        return [ycc[:, :1] - 128 / 255, ycc[:, 1:2], ycc[:, 2:]]

    def _join(self, planes: list[Tensor]) -> Tensor:
        luma = planes[0] + 128 / 255
        if self.grayscale:
            return luma.expand(-1, 3, -1, -1)
        ycc = torch.cat([luma, *planes[1:]], dim=1)
        return torch.einsum("rc,bchw->brhw", _TO_RGB.to(ycc), ycc)

    @staticmethod
    def _analyse(plane: Tensor, component: _Component) -> tuple[Tensor, Tensor]:
        """The plane at the component's resolution, and its cosine blocks."""
        ry, rx = component.reduce_y, component.reduce_x
        height, width = plane.shape[-2:]
        plane = F.pad(plane, (0, -width % rx, 0, -height % ry), mode="replicate")
        reduced = F.avg_pool2d(plane, (ry, rx)) if ry * rx > 1 else plane
        rows, columns = component.coefficients.shape[:2]
        pad = (0, columns * 8 - reduced.shape[-1], 0, rows * 8 - reduced.shape[-2])
        padded = F.pad(reduced, pad, mode="replicate")
        blocks = padded[0, 0].reshape(rows, 8, columns, 8).transpose(1, 2)
        dct = _DCT.to(blocks)
        return reduced, dct @ blocks @ dct.T


def _from_blocks(blocks: Tensor) -> Tensor:
    rows, columns = blocks.shape[:2]
    return blocks.transpose(1, 2).reshape(1, 1, rows * 8, columns * 8)
