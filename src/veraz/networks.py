"""Denoiser architectures, matching the layout of the published weights.

FFDNet (Zhang et al., 2018) and DRUNet (Zhang et al., 2021) are both
trained with a pixel-wise loss to predict the clean image, and take the
noise level as an input. Neither has an adversarial or perceptual loss.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FFDNet(nn.Module):
    """Convolutional denoiser working on 2x2 sub-images."""

    multiple = 2

    def __init__(self, channels: int = 3, width: int = 96, depth: int = 12) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(channels * 4 + 1, width, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU()]
        layers.append(nn.Conv2d(width, channels * 4, 3, padding=1))
        self.model = nn.Sequential(*layers)

    def forward(self, image: Tensor, sigma: Tensor) -> Tensor:
        x = torch.cat([F.pixel_unshuffle(image, 2), F.avg_pool2d(sigma, 2)], dim=1)
        result: Tensor = F.pixel_shuffle(self.model(x), 2)
        return result


class _ResBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        change: Tensor = self.res(x)
        return x + change


class DRUNet(nn.Module):
    """U-Net with residual blocks and no biases."""

    multiple = 8

    def __init__(self, channels: int = 3, widths: tuple[int, ...] = (64, 128, 256, 512)) -> None:
        super().__init__()
        w1, w2, w3, w4 = widths
        self.m_head = nn.Conv2d(channels + 1, w1, 3, padding=1, bias=False)
        self.m_down1 = self._down(w1, w2)
        self.m_down2 = self._down(w2, w3)
        self.m_down3 = self._down(w3, w4)
        self.m_body = nn.Sequential(*(_ResBlock(w4) for _ in range(4)))
        self.m_up3 = self._up(w4, w3)
        self.m_up2 = self._up(w3, w2)
        self.m_up1 = self._up(w2, w1)
        self.m_tail = nn.Conv2d(w1, channels, 3, padding=1, bias=False)

    @staticmethod
    def _down(width: int, out: int) -> nn.Sequential:
        return nn.Sequential(
            *(_ResBlock(width) for _ in range(4)), nn.Conv2d(width, out, 2, stride=2, bias=False)
        )

    @staticmethod
    def _up(width: int, out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(width, out, 2, stride=2, bias=False),
            *(_ResBlock(out) for _ in range(4)),
        )

    def forward(self, image: Tensor, sigma: Tensor) -> Tensor:
        x1 = self.m_head(torch.cat([image, sigma], dim=1))
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        result: Tensor = self.m_tail(x + x1)
        return result


class _DenseBlock(nn.Module):
    def __init__(self, width: int, growth: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(width, growth, 3, padding=1)
        self.conv2 = nn.Conv2d(width + growth, growth, 3, padding=1)
        self.conv3 = nn.Conv2d(width + 2 * growth, growth, 3, padding=1)
        self.conv4 = nn.Conv2d(width + 3 * growth, growth, 3, padding=1)
        self.conv5 = nn.Conv2d(width + 4 * growth, width, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        features = x
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            features = torch.cat([features, F.leaky_relu(conv(features), 0.2)], dim=1)
        change: Tensor = self.conv5(features)
        return x + 0.2 * change


class _RRDB(nn.Module):
    def __init__(self, width: int, growth: int) -> None:
        super().__init__()
        self.rdb1 = _DenseBlock(width, growth)
        self.rdb2 = _DenseBlock(width, growth)
        self.rdb3 = _DenseBlock(width, growth)

    def forward(self, x: Tensor) -> Tensor:
        change: Tensor = self.rdb3(self.rdb2(self.rdb1(x)))
        return x + 0.2 * change


class RRDBNet(nn.Module):
    """Generator of Real-ESRGAN (Wang et al., 2021): image in, 4x image out.

    Unlike the denoisers above it was trained with an adversarial loss, to
    produce textures that look real. They are plausible, not recovered.
    """

    scale = 4

    def __init__(self, channels: int = 3, width: int = 64, growth: int = 32, blocks: int = 23) -> None:
        super().__init__()
        self.conv_first = nn.Conv2d(channels, width, 3, padding=1)
        self.body = nn.Sequential(*(_RRDB(width, growth) for _ in range(blocks)))
        self.conv_body = nn.Conv2d(width, width, 3, padding=1)
        self.conv_up1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv_up2 = nn.Conv2d(width, width, 3, padding=1)
        self.conv_hr = nn.Conv2d(width, width, 3, padding=1)
        self.conv_last = nn.Conv2d(width, channels, 3, padding=1)

    def forward(self, image: Tensor) -> Tensor:
        first = self.conv_first(image)
        x = first + self.conv_body(self.body(first))
        for conv in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(conv(F.interpolate(x, scale_factor=2, mode="nearest")), 0.2)
        result: Tensor = self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))
        return result
