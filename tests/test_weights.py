import hashlib
import io
import pickle
import urllib.error
from dataclasses import replace

import pytest
from conftest import needs

from veraz import weights
from veraz.weights import MODELS, WeightsError, _TensorUnpickler, download, load_network, models_dir

CONTENT = b"weights"


@pytest.fixture
def internet(monkeypatch, tmp_path):
    """Maps each URL to its content. Whatever is not in it cannot be reached."""
    pages: dict[str, bytes] = {}

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        if url not in pages:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]
        return io.BytesIO(pages[url])

    small = replace(MODELS["ffdnet"], size=len(CONTENT), sha256=hashlib.sha256(CONTENT).hexdigest())
    monkeypatch.setitem(MODELS, "ffdnet", small)
    monkeypatch.setattr(weights.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("VERAZ_MODELS_DIR", str(tmp_path))
    return pages


@pytest.mark.parametrize("copy", [None, b"damaged"])
def test_download_falls_back_to_the_author(internet, copy):
    mirror, author = MODELS["ffdnet"].sources
    internet[author] = CONTENT
    if copy is not None:
        internet[mirror] = copy
    assert download("ffdnet").read_bytes() == CONTENT


def test_a_damaged_download_is_never_kept(internet, tmp_path):
    for url in MODELS["ffdnet"].sources:
        internet[url] = b"damaged"
    with pytest.raises(WeightsError, match="SHA-256"):
        download("ffdnet")
    assert list(tmp_path.iterdir()) == []


def test_the_non_commercial_model_comes_only_from_its_author():
    assert [name for name, spec in MODELS.items() if len(spec.sources) == 1] == ["gfpgan"]
    assert "TencentARC" in MODELS["gfpgan"].sources[0]


def test_an_installed_package_keeps_its_models_outside_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("VERAZ_MODELS_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "data"))
    monkeypatch.setattr(weights, "__file__", str(tmp_path / "lib" / "veraz" / "weights.py"))
    assert models_dir() == tmp_path / "data" / "veraz" / "models"


def test_weights_loader_refuses_code(tmp_path):
    class Attack:
        def __reduce__(self):
            return print, ("executed",)

    path = tmp_path / "weights.pth"
    path.write_bytes(pickle.dumps(Attack()))
    with path.open("rb") as file, pytest.raises(WeightsError, match="refusing"):
        _TensorUnpickler(file).load()


@pytest.mark.parametrize(
    "name", [pytest.param(name, marks=needs(name)) for name, spec in MODELS.items() if spec.build]
)
def test_published_weights_fit_the_networks(name):
    assert not load_network(name).training
