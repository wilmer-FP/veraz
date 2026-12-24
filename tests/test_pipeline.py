import io
import itertools
from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import add_noise, encode, needs, psnr, smooth_scene
from PIL import Image

from veraz import pipeline, priors
from veraz.faces import _LAYOUT, Face, FaceRestorer, find_faces
from veraz.generator import Generator
from veraz.photo import UnsupportedImage, read_mask, read_photo, write_png
from veraz.pipeline import Options, restore
from veraz.priors import NeuralPrior, spans
from veraz.report import result_png


def decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)))


def test_clean_photo_is_returned_untouched(scene):
    data = encode(scene)
    result = restore(read_photo(data), Options(engine="tv"))
    assert not result.changed
    assert np.array_equal(decode(write_png(result.after)), decode(data))


def test_noisy_photo_is_improved_and_checked(scene):
    result = restore(read_photo(encode(add_noise(scene, 15))), Options(engine="tv"))
    assert result.analysis.degradation == "noise"
    assert psnr(scene, result.after.pixels) > psnr(scene, result.before.pixels) + 4
    assert all(check.passed for check in result.checks)


def test_compressed_photo_is_detected_and_stays_compatible(scene):
    result = restore(read_photo(encode(scene, "JPEG", quality=15)), Options(engine="tv"))
    assert result.analysis.degradation == "jpeg"
    assert next(c for c in result.checks if "JPEG" in c.name).passed


def test_enlarging_changes_size_and_keeps_alpha(scene):
    rgba = np.dstack([scene, np.full(scene.shape[:2], 0.5, np.float32)])
    result = restore(read_photo(encode(rgba)), Options(noise=0, scale=2, engine="tv"))
    out = decode(write_png(result.after))
    assert out.shape == (512, 640, 4)
    assert np.ptp(out[..., 3]) <= 1
    assert result.checks[0].passed


def test_noise_can_be_removed_by_hand_when_it_is_not_detected(scene):
    """Noise that a camera has already smoothed measures close to nothing."""
    import cv2

    noise = np.random.default_rng(2).normal(0, 1, scene.shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.6)
    photo = read_photo(encode(np.clip(scene + noise * (5 / 255 / noise.std()), 0, 1)))
    assert not restore(photo, Options(engine="tv")).changed
    result = restore(photo, Options(noise=10, engine="tv"))
    assert psnr(scene, result.after.pixels) > psnr(scene, photo.pixels) + 1


def test_noise_and_jpeg_can_be_fixed_together(scene):
    photo = read_photo(encode(scene, "JPEG", quality=15))
    both = restore(photo, Options(noise=4, engine="tv"))
    assert both.steps == [
        "Artefactos JPEG reducidos",
        "Ruido reducido",
    ]
    assert not restore(photo, Options(jpeg=False, engine="tv")).changed


def test_sharpening_a_sharp_photo_is_reported_and_has_no_halos():
    rng = np.random.default_rng(0)
    texture = np.repeat(rng.random((200, 200, 1), np.float32), 3, axis=2) * 0.6 + 0.2
    result = restore(read_photo(encode(texture)), Options(noise=0, blur=1.5, engine="tv"))
    checks = {check.name: check.passed for check in result.checks}
    assert checks == {"Sin halos": True, "La nitidez es creíble": False}


def test_sharpening_a_blurred_photo_helps_even_with_grain(scene):
    import cv2

    scene = scene[:160]  # the one-pixel lines below do not survive the blur
    blurred = add_noise(cv2.GaussianBlur(scene, (0, 0), 1.0), 1.5)
    result = restore(read_photo(encode(blurred)), Options(noise=0, blur=1.0, engine="tv"))
    assert psnr(scene, result.after.pixels) > psnr(scene, blurred) + 1
    assert all(check.passed for check in result.checks)


def test_black_and_white_stays_black_and_white(scene):
    gray = np.repeat(add_noise(scene[..., :1], 12), 3, axis=2)
    result = restore(read_photo(encode(gray)), Options(engine="tv"))
    assert result.changed
    assert np.ptp(result.after.pixels, axis=2).max() == 0


def test_orientation_is_applied_and_metadata_dropped(scene):
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x0110] = "Camera"
    photo = read_photo(encode(scene, "JPEG", quality=95, exif=exif))
    out = Image.open(io.BytesIO(write_png(photo)))
    assert out.size == (scene.shape[0], scene.shape[1])
    assert not dict(out.getexif())


def test_colour_profile_is_kept(scene):
    from PIL import ImageCms

    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    out = Image.open(io.BytesIO(write_png(read_photo(encode(scene, icc_profile=profile)))))
    assert out.info["icc_profile"] == profile


@pytest.mark.parametrize("data", [b"", b"not an image", encode(smooth_scene())[:900]])
def test_broken_files_are_rejected(data):
    with pytest.raises(UnsupportedImage):
        read_photo(data)


def test_tiny_images_are_rejected():
    with pytest.raises(UnsupportedImage, match="pequeña"):
        read_photo(encode(smooth_scene()[:40, :40]))


@pytest.mark.parametrize("bad", [{"noise": 99}, {"scale": 3}, {"blur": 5}])
def test_options_are_validated(bad):
    with pytest.raises(ValueError, match="debe"):
        Options(**bad)


def test_result_size_is_limited(scene, monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_OUTPUT_PIXELS", 100_000)
    with pytest.raises(ValueError, match="megapíxeles"):
        restore(read_photo(encode(scene)), Options(scale=4, engine="tv"))


def test_progress_grows_and_can_stop_the_work(scene):
    photo = read_photo(encode(add_noise(scene, 15)))
    seen: list[float] = []
    restore(photo, Options(engine="tv", scale=2), on_progress=seen.append)
    assert seen == sorted(seen)
    assert seen[-1] > 0.95

    def stop(done: float) -> None:
        if done > 0.3:
            raise priors.Cancelled

    with pytest.raises(priors.Cancelled):
        restore(photo, Options(engine="tv"), on_progress=stop)


def test_spans_cover_everything_on_the_network_grid():
    for length in (1, 511, 512, 513, 2000, 4001):
        pieces = spans(length, 512, 32)
        assert pieces[0][0] == 0
        assert pieces[-1][1] == length
        assert all(a[1] == b[0] for a, b in itertools.pairwise(pieces))
        assert all(start % 8 == 0 and end - start <= 512 for start, end in pieces)


def test_tiles_leave_no_seams():
    from veraz.networks import FFDNet

    torch.manual_seed(0)
    prior = NeuralPrior("ffdnet", FFDNet().eval(), torch.device("cpu"))
    image = torch.rand(1, 3, 300, 420)
    whole = prior.denoise(image, 0.1)
    prior.tile = 128
    assert torch.allclose(prior.denoise(image, 0.1), whole, atol=1e-5)


class FlatGenerator(Generator):
    """Stands in for the network: enlarges and adds a pattern of its own."""

    def __init__(self) -> None:
        super().__init__(torch.nn.Identity(), torch.device("cpu"))
        self._network = lambda x: torch.nn.functional.interpolate(x, scale_factor=4) * 0.8


@pytest.fixture
def generator(monkeypatch):
    generator = FlatGenerator()
    monkeypatch.setattr(pipeline, "get_generator", lambda: generator)
    return generator


@pytest.mark.parametrize(("strength", "scale"), [(1, 1), (1.5, 1), (2, 2), (3, 4)])
def test_rebuilding_keeps_size_and_colours(scene, generator, strength, scale):
    photo = read_photo(encode(scene))
    seen: list[float] = []
    result = restore(photo, Options(rebuild=strength, scale=scale, engine="tv"), on_progress=seen.append)
    assert result.after.pixels.shape == (256 * scale, 320 * scale, 3)
    assert result.generated
    assert seen[-1] > 0.95
    # The generator darkens everything by a fifth; the correction undoes it.
    assert abs(float(result.after.pixels.mean() - scene.mean())) < 1 / 255


class CopyingRestorer(FaceRestorer):
    """Stands in for the face network: paints the whole face white."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._network = lambda x: torch.ones_like(x)


def frontal(eyes: tuple[float, float], distance: float, tilt: float = 0.0) -> Face:
    """A face whose landmarks follow the layout the network expects."""
    turn = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
    shape = (_LAYOUT - _LAYOUT[:2].mean(axis=0)) * distance / 125.92
    landmarks = (shape @ turn.T + eyes).astype(np.float32)
    low, high = landmarks.min(axis=0), landmarks.max(axis=0)
    return Face(np.concatenate([low, high - low]).astype(np.float32), landmarks, 0.9)


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("tilt", [0.0, 0.6])
def test_a_face_is_redrawn_in_its_place(scale, tilt):
    photo = np.full((300, 360, 3), 0.4, np.float32)
    photo[..., 0] = 0.6
    canvas = np.repeat(np.repeat(photo, scale, axis=0), scale, axis=1)
    face = frontal((200, 130), 30, tilt)
    restorer = CopyingRestorer()
    # Detail that the network adds: a bright line across the eyes.
    layout = torch.zeros(1, 3, 512, 512)
    layout[..., 236:244, 150:360] = 0.3
    restorer._network = lambda x: x + layout
    result = restorer.redraw(photo, canvas, face, scale, FlatGenerator())
    change = np.abs(result - canvas).max(axis=2)
    rows, columns = np.nonzero(change > change.max() / 2)
    middle = np.array([columns.mean(), rows.mean()]) / scale
    assert np.allclose(middle, (200, 130), atol=1.5)
    # Only light changes: the difference between channels stays.
    assert np.abs((result[..., 0] - result[..., 1]) - 0.2).max() < 0.06
    assert change[:10].max() == 0


def test_faces_larger_than_the_network_are_left_to_the_generator():
    restorer = CopyingRestorer()
    assert restorer.usable(frontal((500, 500), 120), strength=1)
    assert not restorer.usable(frontal((500, 500), 400), strength=1)


@needs("yunet")
def test_no_faces_are_found_where_there_are_none(scene):
    assert find_faces(scene) == []


def test_the_share_of_invented_detail_is_respected(scene, generator):
    photo = read_photo(encode(scene))
    none = restore(photo, Options(rebuild=1, invented=0, engine="tv"))
    assert np.allclose(none.after.pixels, photo.pixels, atol=1e-6)
    assert float(np.abs(none.difference).max()) == 0


def test_generated_images_say_so(scene, generator):
    photo = read_photo(encode(scene))
    rebuilt = Image.open(io.BytesIO(result_png(restore(photo, Options(rebuild=1, engine="tv")))))
    assert "red neuronal" in rebuilt.text["Comment"]
    faithful = Image.open(io.BytesIO(result_png(restore(photo, Options(noise=5, engine="tv")))))
    assert not faithful.text


def test_too_large_photos_need_more_strength(scene, generator, monkeypatch):
    monkeypatch.setattr(pipeline, "_MAX_REBUILD_PIXELS", 50_000)
    photo = read_photo(encode(scene))
    with pytest.raises(ValueError, match="elige una mayor"):
        restore(photo, Options(rebuild=1, engine="tv"))
    assert restore(photo, Options(rebuild=2, engine="tv")).changed


def test_generator_tiles_leave_no_seams():
    from veraz.networks import RRDBNet

    torch.manual_seed(0)
    generator = Generator(RRDBNet(width=8, growth=4, blocks=1).eval(), torch.device("cpu"))
    image = torch.rand(1, 3, 90, 130)
    whole = generator(image)
    generator.tile = 80
    assert np.abs(generator(image).astype(int) - whole).max() <= 1


def test_damage_is_filled_and_the_rest_is_untouched(scene):
    scratched = scene.copy()
    mask = np.zeros(scene.shape[:2], bool)
    mask[20:150, 200:206] = True
    scratched[mask] = 1.0
    photo = read_photo(encode(scratched))
    result = restore(photo, Options(noise=0, engine="tv"), mask)
    assert result.steps == ["Daños rellenados"]
    assert result.generated
    assert np.array_equal(result.after.pixels[~mask], photo.pixels[~mask])
    assert psnr(scene[mask], result.after.pixels[mask]) > 25


@pytest.mark.parametrize("orientation", range(1, 9))
def test_marks_follow_the_orientation_of_the_photo(scene, orientation):
    """The user paints on the upright photo; the file may be stored turned."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    photo = read_photo(encode(scene, "JPEG", exif=exif))
    stored = np.zeros(scene.shape[:2], np.float32)
    stored[10:30, 40:90] = 1
    upright = write_png(replace(photo, pixels=np.repeat(stored[..., None], 3, axis=2), icc_profile=None))
    assert np.array_equal(read_mask(upright, photo), stored > 0.5)


def test_marks_of_another_size_are_rejected(scene):
    with pytest.raises(UnsupportedImage, match="tamaño"):
        read_mask(encode(scene[:100]), read_photo(encode(scene)))


@needs("ffdnet", "drunet")
def test_networks_beat_total_variation(scene):
    noisy = read_photo(encode(add_noise(scene, 20)))
    scores = {
        engine: psnr(scene, restore(noisy, Options(engine=engine)).after.pixels)
        for engine in ("tv", "ffdnet", "drunet")
    }
    assert scores["drunet"] > scores["tv"] + 1
    assert scores["ffdnet"] > scores["tv"] + 1


@needs("realesrgan", "yunet", "sface", "gfpgan")
def test_rebuilding_a_blurred_photo_sharpens_it(scene):
    import cv2

    def sharpness(image: np.ndarray) -> float:
        return float(np.abs(np.diff(image, axis=1)).mean())

    blurred = cv2.GaussianBlur(scene[:128, 40:200], (0, 0), 2)
    result = restore(read_photo(encode(blurred)), Options(rebuild=1.5))
    assert result.generated
    assert sharpness(result.after.pixels) > 1.2 * sharpness(result.before.pixels)
    assert all(check.passed for check in result.checks)
