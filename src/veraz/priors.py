"""Denoisers used as image priors, behind one interface.

A prior receives an image and its noise level and returns its best guess of
the clean image. Everything else in the package treats it as a black box.
"""

import logging
import math
from collections.abc import Callable
from functools import cache
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from veraz.weights import load_network

log = logging.getLogger("veraz")


class Cancelled(Exception):
    """The user stopped the restoration."""


type OnWork = Callable[[float], None]


def ignore_work(_pixels: float) -> None:
    pass


class Prior(Protocol):
    name: str
    device: torch.device
    # Called with the pixels just processed. Raising from it stops the work.
    on_work: OnWork

    def denoise(self, image: Tensor, sigma: float) -> Tensor:
        """Denoise a 1x3xHxW image in [0, 1]."""


@cache
def best_device() -> torch.device:
    """The GPU if this build of PyTorch can really use it, else the CPU.

    A card can be detected and still be too old, or too new, for the
    installed build; that only shows when something runs on it.
    """
    if torch.cuda.is_available():
        try:
            F.conv2d(torch.ones(1, 1, 8, 8, device="cuda"), torch.ones(1, 1, 3, 3, device="cuda"))
        except RuntimeError as error:
            log.warning("the GPU cannot be used, falling back to the CPU: %s", error)
        else:
            return torch.device("cuda")
    return torch.device("cpu")


class NeuralPrior:
    """A network applied tile by tile, so memory does not depend on image size."""

    overlap = 32

    def __init__(self, name: str, network: nn.Module, device: torch.device) -> None:
        self.name = name
        self.device = device
        self.tile = 768 if device.type == "cuda" else 512
        self.on_work: OnWork = ignore_work
        self._network = network.to(device)
        self._multiple = int(network.multiple)  # type: ignore[arg-type]

    @torch.inference_mode()
    def denoise(self, image: Tensor, sigma: float) -> Tensor:
        image = image.to(self.device)
        while True:
            try:
                return self._tiled(image, sigma)
            except torch.cuda.OutOfMemoryError:
                if self.tile <= 192:
                    raise
                torch.cuda.empty_cache()
                self.tile //= 2

    def _tiled(self, image: Tensor, sigma: float) -> Tensor:
        height, width = image.shape[-2:]
        out = torch.empty_like(image)
        for top, bottom in spans(height, self.tile, self.overlap):
            for left, right in spans(width, self.tile, self.overlap):
                y0, y1 = max(0, top - self.overlap), min(height, bottom + self.overlap)
                x0, x1 = max(0, left - self.overlap), min(width, right + self.overlap)
                tile = self._run(image[..., y0:y1, x0:x1], sigma)
                out[..., top:bottom, left:right] = tile[..., top - y0 : bottom - y0, left - x0 : right - x0]
                self.on_work((bottom - top) * (right - left))
        return out

    def _run(self, image: Tensor, sigma: float) -> Tensor:
        height, width = image.shape[-2:]
        pad = (0, -width % self._multiple, 0, -height % self._multiple)
        padded = F.pad(image, pad, mode="replicate")
        level = padded.new_full((1, 1, *padded.shape[-2:]), sigma)
        result: Tensor = self._network(padded, level)
        return result[..., :height, :width]


def spans(length: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    """Split a length into spans that fit a tile once the overlap is added.

    Spans start at multiples of 8, because the networks work on a grid of
    2x2 (FFDNet) or 8x8 (DRUNet) pixels and a shifted grid leaves seams.
    """
    if length <= tile:
        return [(0, length)]
    step = (tile - 2 * overlap) // 8 * 8
    return [(start, min(start + step, length)) for start in range(0, length, step)]


class TotalVariationPrior:
    """Rudin-Osher-Fatemi denoising, solved with the Chambolle-Pock method.

    Minimises  ||x - y||^2 / 2 + sum(weight * |grad x|)  with the gradient
    taken jointly over the colour channels. Needs no weights file: it is the
    explainable baseline the networks are compared with.
    """

    name = "tv"
    iterations = 80
    # Weight per unit of noise, chosen for best PSNR on noise of 5 to 50/255.
    strength = 1.0

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.on_work: OnWork = ignore_work

    @torch.inference_mode()
    def denoise(self, image: Tensor, sigma: float) -> Tensor:
        y = image.to(self.device)
        weight = y.new_tensor(max(sigma * self.strength, 1e-6))
        tau = step = 1 / math.sqrt(8)  # tau * step * ||grad||^2 <= 1
        x = x_bar = y
        px, py = torch.zeros_like(y), torch.zeros_like(y)
        for _ in range(self.iterations):
            px = px + step * F.pad(x_bar[..., :, 1:] - x_bar[..., :, :-1], (0, 1))
            py = py + step * F.pad(x_bar[..., 1:, :] - x_bar[..., :-1, :], (0, 0, 0, 1))
            norm = (px.square() + py.square()).sum(dim=1, keepdim=True).sqrt()
            shrink = weight / torch.maximum(norm, weight)
            px, py = px * shrink, py * shrink
            divergence = px - F.pad(px[..., :, :-1], (1, 0)) + py - F.pad(py[..., :-1, :], (0, 0, 1, 0))
            previous, x = x, (x + tau * (divergence + y)) / (1 + tau)
            theta = 1 / math.sqrt(1 + 2 * tau)  # accelerated: the data term is strongly convex
            tau, step = tau * theta, step / theta
            x_bar = x + theta * (x - previous)
            self.on_work(y.shape[-1] * y.shape[-2] / self.iterations)
        return x


@cache
def get_prior(name: str) -> Prior:
    """The prior called name ("drunet", "ffdnet" or "tv"), on the best device."""
    device = best_device()
    if name == "tv":
        return TotalVariationPrior(device)
    return NeuralPrior(name, load_network(name), device)
