"""GFPGAN (Wang et al., 2021), the clean variant used by version 1.4.

A U-Net reads the damaged face and steers a StyleGAN2 generator, trained on
70 000 portraits, towards a sharp face with the same pose and features.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_STYLE = 512
_LEVELS = range(3, 10)  # 8x8 to 512x512
# Channels at each resolution, 2**level pixels wide.
_ENCODER = {2: 256, 3: 256, 4: 256, 5: 256, 6: 256, 7: 128, 8: 64, 9: 32}
_DECODER = {level: 2 * width for level, width in _ENCODER.items()}


def _resize(x: Tensor, scale: float) -> Tensor:
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


def _activate(x: Tensor) -> Tensor:
    return F.leaky_relu(x, 0.2)


class _ResBlock(nn.Module):
    def __init__(self, width: int, out: int, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, out, 3, padding=1)
        self.skip = nn.Conv2d(width, out, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        y = _resize(_activate(self.conv1(x)), self.scale)
        y = _activate(self.conv2(y))
        skip: Tensor = self.skip(_resize(x, self.scale))
        return y + skip


class _ModulatedConv(nn.Module):
    """Convolution whose kernel is rescaled by a style vector."""

    def __init__(self, width: int, out: int, size: int, demodulate: bool, upsample: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, out, width, size, size))
        self.modulation = nn.Linear(_STYLE, width)
        self.demodulate = demodulate
        self.upsample = upsample

    def forward(self, x: Tensor, style: Tensor) -> Tensor:
        batch, width = x.shape[:2]
        weight = self.weight * self.modulation(style).view(batch, 1, width, 1, 1)
        if self.demodulate:
            weight = weight * torch.rsqrt(weight.square().sum(dim=(2, 3, 4), keepdim=True) + 1e-8)
        if self.upsample:
            x = _resize(x, 2)
        size = weight.shape[-1]
        x = x.reshape(1, batch * width, *x.shape[-2:])
        x = F.conv2d(x, weight.view(-1, width, size, size), padding=size // 2, groups=batch)
        return x.view(batch, -1, *x.shape[-2:])


class _StyleConv(nn.Module):
    def __init__(self, width: int, out: int, upsample: bool) -> None:
        super().__init__()
        self.modulated_conv = _ModulatedConv(width, out, 3, demodulate=True, upsample=upsample)
        self.weight = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1, out, 1, 1))

    def forward(self, x: Tensor, style: Tensor, noise: Tensor) -> Tensor:
        x = self.modulated_conv(x, style) * 2**0.5
        return _activate(x + self.weight * noise + self.bias)


class _ToRGB(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.modulated_conv = _ModulatedConv(width, 3, 1, demodulate=False, upsample=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, x: Tensor, style: Tensor, image: Tensor | None = None) -> Tensor:
        rgb: Tensor = self.modulated_conv(x, style) + self.bias
        return rgb if image is None else rgb + _resize(image, 2)


class _Constant(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, _DECODER[2], 4, 4))


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.constant_input = _Constant()
        self.style_conv1 = _StyleConv(_DECODER[2], _DECODER[2], upsample=False)
        self.to_rgb1 = _ToRGB(_DECODER[2])
        self.style_convs = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()
        self.noises = nn.Module()
        self.noises.register_buffer("noise0", torch.empty(1, 1, 4, 4))
        for index, level in enumerate(_LEVELS):
            width, out = _DECODER[level - 1], _DECODER[level]
            self.style_convs += [_StyleConv(width, out, True), _StyleConv(out, out, False)]
            self.to_rgbs.append(_ToRGB(out))
            for offset in (1, 2):
                self.noises.register_buffer(f"noise{2 * index + offset}", torch.empty(1, 1, 2**level, 2**level))

    def forward(self, styles: Tensor, conditions: list[tuple[Tensor, Tensor]]) -> Tensor:
        # The noise saved with the weights, so that a face always comes out the same.
        noise = [self.noises.get_buffer(f"noise{i}") for i in range(2 * len(_LEVELS) + 1)]
        x = self.style_conv1(self.constant_input.weight, styles[:, 0], noise[0])
        image: Tensor = self.to_rgb1(x, styles[:, 1])
        for index, (scale, shift) in enumerate(conditions):
            first = 2 * index + 1
            x = self.style_convs[2 * index](x, styles[:, first], noise[first])
            free, steered = x.chunk(2, dim=1)
            x = torch.cat([free, steered * scale + shift], dim=1)
            x = self.style_convs[2 * index + 1](x, styles[:, first + 1], noise[first + 1])
            image = self.to_rgbs[index](x, styles[:, first + 2], image)
        return image


def _condition(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(width, width, 3, padding=1)
    )


class GFPGAN(nn.Module):
    """1x3x512x512 aligned face in [0, 1] in, the same face restored out."""

    size = 512
    # In the published file but not used to restore an image.
    unused = ("toRGB.", "stylegan_decoder.style_mlp.")

    def __init__(self) -> None:
        super().__init__()
        self.conv_body_first = nn.Conv2d(3, _ENCODER[9], 1)
        self.conv_body_down = nn.ModuleList(
            _ResBlock(_ENCODER[level], _ENCODER[level - 1], 0.5) for level in reversed(_LEVELS)
        )
        self.final_conv = nn.Conv2d(_ENCODER[2], _ENCODER[2], 3, padding=1)
        self.conv_body_up = nn.ModuleList(
            _ResBlock(_ENCODER[level - 1], _ENCODER[level], 2) for level in _LEVELS
        )
        self.final_linear = nn.Linear(_ENCODER[2] * 16, (2 * len(_LEVELS) + 2) * _STYLE)
        self.stylegan_decoder = _Decoder()
        self.condition_scale = nn.ModuleList(_condition(_ENCODER[level]) for level in _LEVELS)
        self.condition_shift = nn.ModuleList(_condition(_ENCODER[level]) for level in _LEVELS)

    def forward(self, face: Tensor) -> Tensor:
        x = _activate(self.conv_body_first(face * 2 - 1))
        skips: list[Tensor] = []
        for block in self.conv_body_down:
            x = block(x)
            skips.append(x)
        x = _activate(self.final_conv(x))
        styles = self.final_linear(x.flatten(1)).view(len(x), -1, _STYLE)
        conditions = []
        for block, scale, shift in zip(
            self.conv_body_up, self.condition_scale, self.condition_shift, strict=True
        ):
            x = block(x + skips.pop())
            conditions.append((scale(x), shift(x)))
        image: Tensor = self.stylegan_decoder(styles, conditions)
        return image / 2 + 0.5
