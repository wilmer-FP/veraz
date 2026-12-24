"""The forward model of a photo: how a sharp image becomes the one we have.

A = (reduce by an integer factor) after (Gaussian blur). Both steps are
symmetric convolutions, so the adjoint is exact and conjugate gradient can
solve the systems that keep a result consistent with its input.
"""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F


def conjugate_gradient(
    apply: Callable[[Tensor], Tensor], b: Tensor, x: Tensor, iterations: int, tolerance: float
) -> Tensor:
    """Solve apply(x) = b for a symmetric positive definite apply.

    Stops when the residual falls below tolerance times the norm of b.
    """
    r = b - apply(x)
    p = r
    rr = r.square().sum()
    limit = tolerance**2 * b.square().sum()
    for _ in range(iterations):
        if rr <= limit:
            break
        ap = apply(p)
        alpha = rr / (p * ap).sum()
        x = x + alpha * p
        r = r - alpha * ap
        previous, rr = rr, r.square().sum()
        p = r + (rr / previous) * p
    return x


def _gaussian_kernel(sigma: float) -> Tensor:
    radius = max(1, round(3 * sigma))
    t = torch.arange(-radius, radius + 1.0)
    kernel = torch.exp(-t.square() / (2 * sigma**2))
    return kernel / kernel.sum()


def _reduction_kernel(scale: int) -> Tensor:
    """Bicubic kernel (a = -0.5) widened by scale, as antialiased resizing uses."""
    t = ((torch.arange(4.0 * scale) + 0.5) / scale - 2).abs()
    near = 1.5 * t**3 - 2.5 * t**2 + 1
    far = -0.5 * t**3 + 2.5 * t**2 - 4 * t + 2
    kernel = torch.where(t <= 1, near, far)
    return kernel / kernel.sum()


class ForwardModel:
    """x -> reduce(blur(x)), with zero borders. Pad images before using it."""

    def __init__(self, scale: int = 1, blur: float = 0.0) -> None:
        self.scale = scale
        self.blur = blur
        self._gaussian = _gaussian_kernel(blur) if blur > 0 else None
        self._reduction = _reduction_kernel(scale) if scale > 1 else None

    def __call__(self, x: Tensor) -> Tensor:
        if self._gaussian is not None:
            x = _separable(x, self._gaussian, 1, len(self._gaussian) // 2)
        if self._reduction is not None:
            x = _separable(x, self._reduction, self.scale, 3 * self.scale // 2)
        return x

    def adjoint(self, y: Tensor) -> Tensor:
        if self._reduction is not None:
            y = _separable(y, self._reduction, self.scale, 3 * self.scale // 2, transpose=True)
        if self._gaussian is not None:
            y = _separable(y, self._gaussian, 1, len(self._gaussian) // 2)
        return y

    def fit(self, y: Tensor, guess: Tensor, weight: float) -> Tensor:
        """argmin ||A x - y||^2 + weight * ||x - guess||^2."""
        return conjugate_gradient(
            lambda x: self.adjoint(self(x)) + weight * x,
            self.adjoint(y) + weight * guess,
            guess,
            iterations=40,
            tolerance=1e-4,
        )


def _separable(x: Tensor, kernel: Tensor, stride: int, padding: int, transpose: bool = False) -> Tensor:
    channels = x.shape[1]
    kernel = kernel.to(x)
    convolve = F.conv_transpose2d if transpose else F.conv2d
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    x = convolve(x, horizontal, stride=(1, stride), padding=(0, padding), groups=channels)
    return convolve(x, vertical, stride=(stride, 1), padding=(padding, 0), groups=channels)
