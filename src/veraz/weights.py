"""Download, verify and load the published weights.

The files were published by their authors; THIRD_PARTY.md lists them with
their licences. Those that may be redistributed freely are also attached to
a release of this repository, which is tried first. Most are pickles, which
can run code when loaded, so two checks apply: the SHA-256 must match the one
pinned here, and only what is needed to rebuild tensors may be unpickled.
"""

import collections
import contextlib
import hashlib
import os
import pickle
import types
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

from veraz.face_network import GFPGAN
from veraz.networks import DRUNet, FFDNet, RRDBNet

_MIRROR = "https://github.com/wilmer-FP/veraz/releases/download/models-v1/"
_KAIR = "https://github.com/cszn/KAIR/releases/download/v1.0/"
_REAL_ESRGAN = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
_GFPGAN = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/"
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"


class WeightsError(RuntimeError):
    """The weights are missing or are not the expected file."""


@dataclass(frozen=True)
class Weights:
    release: str
    filename: str
    size: int
    sha256: str
    # None for the ONNX files, which OpenCV opens by itself.
    build: Callable[[], nn.Module] | None
    # Files saved before PyTorch 1.6, which its own safe loader rejects.
    legacy: bool = False
    mirrored: bool = True

    @property
    def sources(self) -> tuple[str, ...]:
        author = self.release + self.filename
        return (_MIRROR + self.filename, author) if self.mirrored else (author,)


MODELS = {
    "drunet": Weights(
        _KAIR,
        "drunet_color.pth",
        130_579_305,
        "479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4",
        DRUNet,
        legacy=True,
    ),
    "ffdnet": Weights(
        _KAIR,
        "ffdnet_color.pth",
        3_411_551,
        "286f04f7e3a20254c067ba95efb5d3339f4fc8a09a365a93cd469184d4cdb279",
        FFDNet,
        legacy=True,
    ),
    "realesrgan": Weights(
        _REAL_ESRGAN,
        "RealESRGAN_x4plus.pth",
        67_040_989,
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        RRDBNet,
    ),
    "gfpgan": Weights(
        _GFPGAN,
        "GFPGANv1.4.pth",
        348_632_874,
        "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
        GFPGAN,
        legacy=True,
        mirrored=False,  # parts of it are limited to non-commercial use
    ),
    "yunet": Weights(
        _ZOO + "face_detection_yunet/",
        "face_detection_yunet_2023mar.onnx",
        232_589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        None,
    ),
    "sface": Weights(
        _ZOO + "face_recognition_sface/",
        "face_recognition_sface_2021dec.onnx",
        38_696_353,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        None,
    ),
}
FACE_MODELS = ("gfpgan", "yunet", "sface")


def models_dir() -> Path:
    if configured := os.environ.get("VERAZ_MODELS_DIR"):
        return Path(configured)
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file():
        return checkout / "models"
    # Installed as a package: keep the models outside the environment.
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(base) / "veraz" / "models"


def is_installed(name: str) -> bool:
    path = models_dir() / MODELS[name].filename
    return path.is_file() and path.stat().st_size == MODELS[name].size


@cache
def installed_path(name: str) -> Path:
    """Where the weights are, once checked."""
    spec = MODELS[name]
    path = models_dir() / spec.filename
    if not path.is_file():
        raise WeightsError(f"{spec.filename} is not installed; run: veraz download")
    if _sha256(path) != spec.sha256:
        raise WeightsError(f"{path} does not match the expected SHA-256; delete it and download it again")
    return path


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(name: str, progress: Callable[[float], None] = lambda _: None) -> Path:
    """Download the weights unless a verified copy is already there."""
    spec = MODELS[name]
    target = models_dir() / spec.filename
    if target.is_file() and _sha256(target) == spec.sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    *mirrors, author = spec.sources
    for url in mirrors:
        with contextlib.suppress(OSError, WeightsError):
            return _fetch(url, spec, target, progress)
    return _fetch(author, spec, target, progress)


def _fetch(url: str, spec: Weights, target: Path, progress: Callable[[float], None]) -> Path:
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as reply, partial.open("wb") as out:
        done = 0
        while chunk := reply.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            progress(done / spec.size)
    if _sha256(partial) != spec.sha256:
        partial.unlink()
        raise WeightsError(f"{spec.filename}: the downloaded file does not match the expected SHA-256")
    partial.replace(target)
    return target


_ALLOWED = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch", "FloatStorage"): torch.FloatStorage,
}


class _TensorUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return _ALLOWED[module, name]
        except KeyError:
            raise WeightsError(f"refusing to load {module}.{name} from a weights file") from None


def _restricted_pickle() -> types.ModuleType:
    module = types.ModuleType("restricted_pickle")
    module.__dict__.update(
        Unpickler=_TensorUnpickler,
        load=lambda file, **options: _TensorUnpickler(file, **options).load(),
        UnpicklingError=pickle.UnpicklingError,
    )
    return module


def load_network(name: str) -> nn.Module:
    spec = MODELS[name]
    assert spec.build is not None
    path = installed_path(name)
    if spec.legacy:
        state = torch.load(path, map_location="cpu", pickle_module=_restricted_pickle(), weights_only=False)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("params_ema", state)
    network = spec.build()
    unused = getattr(network, "unused", ())
    network.load_state_dict({k: v for k, v in state.items() if not k.startswith(unused)})
    return network.eval().requires_grad_(False)
