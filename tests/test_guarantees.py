"""What Veraz promises about a result, whatever the prior proposes."""

import numpy as np
import pytest
import torch
from conftest import add_noise, encode, psnr, smooth_scene

from veraz.fidelity import keep_colour, limit_residual, structure_in_residual
from veraz.jpeg import JpegConstraint
from veraz.noise import estimate_noise
from veraz.operators import ForwardModel, conjugate_gradient
from veraz.photo import read_photo
from veraz.priors import TotalVariationPrior
from veraz.restore import (
    denoise,
    enlarge,
    reduction_error,
    remove_jpeg_artifacts,
    to_tensor,
)

CPU = torch.device("cpu")


class InventingPrior:
    """The worst prior: ignores the image and paints something else."""

    name = "inventing"
    device = CPU

    def __init__(self) -> None:
        self.on_work = lambda _pixels: None

    def denoise(self, image, sigma):
        generator = torch.Generator().manual_seed(0)
        return torch.rand(image.shape, generator=generator)


@pytest.mark.parametrize("subsampling", [0, 1, 2])
def test_jpeg_result_agrees_with_the_file_even_with_a_bad_prior(scene, subsampling):
    photo = read_photo(encode(scene, "JPEG", quality=30, subsampling=subsampling))
    # Mid-range scene: the final clamp to [0, 1] does not interfere.
    projected = photo.jpeg.project(InventingPrior().denoise(to_tensor(photo.pixels, CPU), 0.1), 0.5)
    assert float(photo.jpeg.violation(projected).max()) <= 0.5 + 1e-3


def test_the_true_image_is_allowed_by_the_jpeg(scene):
    photo = read_photo(encode(scene, "JPEG", quality=30, subsampling=0))
    violation = photo.jpeg.violation(to_tensor(np.rint(scene * 255) / 255, CPU))
    assert float((violation <= 0.51).float().mean()) > 0.999


def test_black_and_white_jpeg(scene):
    gray = read_photo(encode(scene[..., 0], "JPEG", quality=40))
    assert gray.grayscale
    assert gray.jpeg.grayscale
    projected = gray.jpeg.project(InventingPrior().denoise(to_tensor(gray.pixels, CPU), 0.1))
    assert float(gray.jpeg.violation(projected).max()) <= 0.5 + 1e-3


def test_jpeg_blocks_cut_by_the_border_are_approximate():
    """Pixels outside the image are unknown, so only whole blocks are exact."""
    photo = read_photo(encode(smooth_scene(131, 173), "JPEG", quality=40, subsampling=2))
    restored = remove_jpeg_artifacts(photo.pixels, photo.jpeg, TotalVariationPrior(CPU))
    assert restored.shape == (131, 173, 3)
    assert float((photo.jpeg.violation(to_tensor(restored, CPU)) <= 0.5).float().mean()) > 0.99


def test_removing_jpeg_artifacts_gets_closer_to_the_original(scene):
    photo = read_photo(encode(scene, "JPEG", quality=15, subsampling=0))
    restored = remove_jpeg_artifacts(photo.pixels, photo.jpeg, TotalVariationPrior(CPU))
    assert psnr(scene, restored) > psnr(scene, photo.pixels) + 0.5


def test_a_file_that_is_not_jpeg_has_no_constraint(scene):
    assert read_photo(encode(scene)).jpeg is None


@pytest.mark.parametrize(("scale", "blur"), [(2, 0.0), (4, 0.0), (1, 1.0), (2, 0.8)])
def test_adjoint_is_exact(scale, blur):
    model = ForwardModel(scale, blur)
    x, y = (
        torch.rand(1, 3, 40, 48, dtype=torch.float64),
        torch.rand(1, 3, 40 // scale, 48 // scale, dtype=torch.float64),
    )
    assert float((model(x) * y).sum()) == pytest.approx(float((x * model.adjoint(y)).sum()), rel=1e-9)


@pytest.mark.parametrize("scale", [2, 4])
def test_enlarged_result_reduces_to_the_input_even_with_a_bad_prior(scene, scale):
    model = ForwardModel(scale)
    enlarged = enlarge(scene, scale, InventingPrior())
    assert enlarged.shape == (scene.shape[0] * scale, scene.shape[1] * scale, 3)
    # An honest prior stays far below one level; clamping random pixels to
    # [0, 1] is what keeps this one from being exact.
    assert reduction_error(scene, enlarged, model) < 8


def test_enlarging_beats_bicubic(scene):
    import cv2

    scene = scene[:160]  # total variation cannot follow the one-pixel lines below
    model = ForwardModel(2)
    small = model(to_tensor(scene, CPU))[0].permute(1, 2, 0).numpy()
    small = np.rint(np.clip(small, 0, 1) * 255).astype(np.float32) / 255
    enlarged = enlarge(small, 2, TotalVariationPrior(CPU))
    bicubic = cv2.resize(small, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    inner = np.s_[8:-8, 8:-8]
    assert psnr(scene[inner], enlarged[inner]) > psnr(scene[inner], bicubic[inner]) + 1
    assert reduction_error(small, enlarged, model) < 0.5


def test_conjugate_gradient_solves_a_known_system():
    matrix = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    b = torch.tensor([1.0, 2.0], dtype=torch.float64)
    x = conjugate_gradient(lambda v: matrix @ v, b, torch.zeros_like(b), 10, 1e-12)
    assert torch.allclose(x, torch.linalg.solve(matrix, b))


def test_limit_residual_gives_back_removed_detail(scene):
    """A prior that erases the fine lines must not get away with it."""
    before = add_noise(scene, 5)
    after = scene.copy()
    after[160:240] = scene[165, 0]  # wipes the lines out
    limited, share = limit_residual(before, after, 5 / 255)
    lines = np.s_[176:225, 40:280]
    assert psnr(before[lines], limited[lines]) > psnr(before[lines], after[lines]) + 10
    assert share > 0.2


def test_limit_residual_leaves_honest_denoising_alone(scene):
    before = add_noise(scene, 10)
    limited, share = limit_residual(before, scene, 10 / 255)
    assert share < 0.02
    assert psnr(scene, limited) > psnr(scene, before) + 15


def test_no_neighbourhood_changes_more_than_the_noise(scene):
    import cv2

    before = add_noise(scene, 6)
    limited, _ = limit_residual(before, np.full_like(scene, 0.5), 6 / 255)
    change = cv2.blur(np.square(before - limited).mean(axis=2), (17, 17))
    assert float(np.sqrt(change.max())) * 255 < 6 * 1.1


def test_colour_is_restored(scene):
    tinted = np.clip(scene * np.array([1.1, 1.0, 0.9], np.float32), 0, 1)
    fixed = keep_colour(scene, tinted)
    assert np.abs(fixed - scene).mean() < 0.15 * np.abs(tinted - scene).mean()


def test_structure_in_residual_tells_noise_from_detail(scene):
    import cv2

    noisy = add_noise(scene, 10)
    assert structure_in_residual(noisy, scene) < 0.2
    assert structure_in_residual(noisy, cv2.GaussianBlur(noisy, (0, 0), 2)) > 0.6


@pytest.mark.parametrize("level", [3, 10, 30])
def test_white_noise_is_measured(scene, level):
    profile = estimate_noise(add_noise(scene, level))
    assert profile.levels[0] * 255 == pytest.approx(level, rel=0.15)
    assert profile.total * 255 == pytest.approx(level, rel=0.2)


def test_correlated_noise_is_not_missed(scene):
    """Noise blurred by demosaicing hides from the finest scale."""
    import cv2

    noise = np.random.default_rng(1).normal(0, 1, scene.shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)
    noise *= 8 / 255 / noise.std()
    profile = estimate_noise(np.clip(scene + noise, 0, 1))
    assert profile.levels[0] * 255 < 5
    assert profile.total * 255 == pytest.approx(8, rel=0.25)


def test_denoising_gets_closer_to_the_original(scene):
    noisy = add_noise(scene, 15)
    cleaned = denoise(noisy, estimate_noise(noisy), TotalVariationPrior(CPU))
    assert psnr(scene, cleaned) > psnr(scene, noisy) + 5


def test_constraint_reads_every_component(scene):
    constraint = JpegConstraint.from_bytes(encode(scene, "JPEG", quality=50, subsampling=2))
    assert [(c.reduce_y, c.reduce_x) for c in constraint.components] == [(1, 1), (2, 2), (2, 2)]
