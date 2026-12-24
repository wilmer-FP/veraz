"""The network that makes detail up, applied tile by tile."""

from functools import cache

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from veraz.priors import OnWork, best_device, ignore_work, spans
from veraz.weights import load_network


class Generator:
    """Turns an image into another four times larger, with plausible texture."""

    scale = 4
    overlap = 24

    def __init__(self, network: nn.Module, device: torch.device) -> None:
        self.device = device
        # Small enough for cards with 6 GB: Windows does not fail when the
        # memory runs out, it swaps and becomes very slow.
        self.tile = 288 if device.type == "cuda" else 256
        self.on_work: OnWork = ignore_work
        self._network = network.to(device)

    @torch.inference_mode()
    def __call__(self, image: Tensor) -> NDArray[np.uint8]:
        """image: 1x3xHxW in [0, 1]. The result is kept in 8 bits because it
        has sixteen times as many pixels."""
        while True:
            try:
                return self._tiled(image)
            except torch.cuda.OutOfMemoryError:
                if self.tile <= 128:
                    raise
                torch.cuda.empty_cache()
                self.tile //= 2

    def _tiled(self, image: Tensor) -> NDArray[np.uint8]:
        height, width = image.shape[-2:]
        scale = self.scale
        out = np.empty((height * scale, width * scale, 3), np.uint8)
        for top, bottom in spans(height, self.tile, self.overlap):
            for left, right in spans(width, self.tile, self.overlap):
                y0, y1 = max(0, top - self.overlap), min(height, bottom + self.overlap)
                x0, x1 = max(0, left - self.overlap), min(width, right + self.overlap)
                tile = self._network(image[..., y0:y1, x0:x1].to(self.device))
                tile = tile[
                    ...,
                    (top - y0) * scale : (bottom - y0) * scale,
                    (left - x0) * scale : (right - x0) * scale,
                ]
                values = (tile[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)
                out[top * scale : bottom * scale, left * scale : right * scale] = values.cpu().numpy()
                self.on_work((bottom - top) * (right - left))
        return out


@cache
def get_generator() -> Generator:
    return Generator(load_network("realesrgan"), best_device())
