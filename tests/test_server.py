import time

import numpy as np
import pytest
from conftest import add_noise, encode
from fastapi.testclient import TestClient

from veraz import server


@pytest.fixture
def client():
    with TestClient(server.create_app(), base_url="http://127.0.0.1:8765") as client:
        yield client


def upload(client, data: bytes):
    return client.post("/api/photos", files={"file": ("photo.png", data)})


def wait(client, key: str) -> dict:
    for _ in range(400):
        job = client.get(f"/api/photos/{key}").json()
        if job["state"] != "working":
            return job
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def test_full_round_trip(client, scene):
    photo = upload(client, encode(add_noise(scene, 15))).json()
    assert (photo["width"], photo["height"]) == (320, 256)
    assert photo["analysis"]["degradation"] == "noise"
    base = f"/api/photos/{photo['id']}"
    assert client.get(f"{base}/after.png").status_code == 404

    assert client.post(f"{base}/restore", json={"engine": "tv"}).status_code == 202
    job = wait(client, photo["id"])
    assert job["state"] == "done"
    assert job["report"]["changed"]
    for name in ("before", "after", "difference"):
        assert client.get(f"{base}/{name}.png").headers["content-type"] == "image/png"


def test_marked_damage_is_filled(client, scene):
    key = upload(client, encode(scene)).json()["id"]
    mask = np.zeros_like(scene)
    mask[50:60, 200:260] = 1
    base = f"/api/photos/{key}"
    assert client.post(f"{base}/mask", files={"file": ("m.png", encode(mask))}).status_code == 202
    assert client.post(f"{base}/mask", files={"file": ("m.png", encode(mask[:80]))}).status_code == 422
    client.post(f"{base}/restore", json={"noise": 0, "engine": "tv", "repair": True})
    report = wait(client, key)["report"]
    assert report["steps"] == ["Daños rellenados"]
    assert report["generated"]


def test_cancel_returns_to_ready(client, scene):
    key = upload(client, encode(add_noise(scene, 15))).json()["id"]
    client.post(f"/api/photos/{key}/restore", json={"engine": "tv", "scale": 4})
    client.post(f"/api/photos/{key}/cancel")
    assert wait(client, key)["state"] == "ready"


def test_bad_files_and_options_are_explained(client, scene):
    reply = upload(client, b"nonsense")
    assert reply.status_code == 422
    assert "imagen" in reply.json()["detail"]
    key = upload(client, encode(scene)).json()["id"]
    assert client.post(f"/api/photos/{key}/restore", json={"scale": 3}).status_code == 422


def test_uploads_are_limited(client, scene, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD", 1000)
    assert upload(client, encode(scene)).status_code == 413


def test_other_sites_cannot_use_it(client, scene):
    files = {"file": ("photo.png", encode(scene))}
    reply = client.post("/api/photos", files=files, headers={"origin": "https://example.com"})
    assert reply.status_code == 403
    assert client.get("/", headers={"host": "example.com"}).status_code == 400


def test_only_the_last_photos_are_kept(client, scene):
    keys = [upload(client, encode(scene)).json()["id"] for _ in range(5)]
    assert client.get(f"/api/photos/{keys[0]}").status_code == 404
    assert client.get(f"/api/photos/{keys[-1]}").status_code == 200


def test_page_and_static_files(client):
    page = client.get("/")
    assert "Veraz" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for name in ("app.js", "style.css", "archivo.woff2", "icon.svg"):
        assert client.get(f"/static/{name}").status_code == 200
