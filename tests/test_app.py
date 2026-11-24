import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from garagesplat import server
from garagesplat.memory import available_gb, budget_gb
from garagesplat.pipeline import PRESETS, fit_to_memory
from garagesplat.preprocess import load_photo


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA", tmp_path / "projects")
    server.DATA.mkdir()
    return TestClient(server.app)


def jpeg(size=(640, 480), exif=None):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)).save(b, "JPEG", **({"exif": exif} if exif else {}))
    return b.getvalue()


def test_system(client):
    r = client.get("/api/system").json()
    assert {e["id"] for e in r["engines"]} == {"sf3d", "triposr", "trellis2"} and len(r["presets"]) == 3


@pytest.mark.parametrize("files,code", [([("photos", ("a.jpg", b"not an image", "image/jpeg"))], 415), ([("photos", ("a.jpg", jpeg((90, 90)), "image/jpeg"))], 415),
                                        ([("photos", (f"{i}.jpg", jpeg(), "image/jpeg")) for i in range(7)], 400)])
def test_bad_uploads(client, files, code):
    assert client.post("/api/projects", files=files).status_code == code
    assert not list(server.DATA.iterdir())  # nothing left behind


def test_unknown_preset(client):
    assert client.post("/api/projects", files={"photos": ("a.jpg", jpeg(), "image/jpeg")}, data={"preset": "ultra"}).status_code == 400


@pytest.mark.parametrize("path", ["/api/projects/../../etc", "/api/projects/zzzzzzzzzzzz", "/api/projects/aaaaaaaaaaaa/files/..%2f..%2fx"])
def test_paths_are_confined(client, path):
    assert client.get(path).status_code == 404


def test_other_sites_are_refused(client):
    assert client.get("/api/system", headers={"host": "evil.example"}).status_code == 403
    assert client.post("/api/projects", headers={"origin": "https://evil.example"}).status_code == 403


@pytest.mark.parametrize("photos,ready,free,want", [(1, True, 12, "sf3d"), (4, True, 12, "triposr"), (1, False, 12, "triposr"), (1, True, 3, "triposr")])
def test_automatic_engine(monkeypatch, photos, ready, free, want):
    from garagesplat import backends
    monkeypatch.setattr(backends.StableFast3D, "availability", classmethod(lambda c: (ready, "")))
    monkeypatch.setattr(backends, "budget_gb", lambda: free)
    assert backends.automatic(photos) == want


def test_advice():
    assert "rear" in server.advice(["front-left"]) and "Great" in server.advice(["front-left", "left", "rear-right"])
    assert "No vehicle" in server.advice([])


def test_memory_governor():
    assert 0 <= budget_gb() < available_gb()
    p, notes = fit_to_memory(PRESETS["high"], 2.0)
    assert p.texture == 1024 and p.resolution <= 192 and notes
    assert fit_to_memory(PRESETS["high"], 16) == (PRESETS["high"], [])


def test_photo_rotation_is_honoured(tmp_path):
    e = Image.Exif()
    e[274] = 6
    (tmp_path / "a.jpg").write_bytes(jpeg((640, 480), e))
    im = load_photo(tmp_path / "a.jpg")
    assert im.size == (480, 640)
