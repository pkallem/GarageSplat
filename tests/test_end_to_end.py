"""Real models on real photos. Needs the weights: `uv run pytest -m models`."""
import json
from pathlib import Path

import pytest
import trimesh

PHOTOS = Path(__file__).parents[1] / "examples/photos"


@pytest.mark.models
def test_quick_build(tmp_path):
    from garagesplat.pipeline import Reconstruction
    seen = []
    files = [(n, PHOTOS / f"{n}.jpg") for n in ("mx5_front_right", "mx5_right", "mx5_rear_right")]
    rep = Reconstruction(tmp_path, "quick", "triposr", lambda t, f, x: seen.append((f, x))).run(files)
    assert [v["facing"] for v in rep.views] == ["front-right", "right", "rear-right"]
    assert rep.metrics["refined"]["iou"] > 0.93 > rep.metrics["initial"]["iou"]
    assert rep.wheels and abs(sum(rep.coverage.values()) - 1) < 0.01
    assert any(x.get("preview") for _, x in seen) and [f for f, _ in seen] == sorted(f for f, _ in seen)
    assert json.loads((tmp_path / "report.json").read_text())["seconds"] > 0
    size = trimesh.load(tmp_path / "refined.glb").extents
    assert 0.33 < size[0] / size[2] < 0.5 and 0.24 < size[1] / size[2] < 0.42


@pytest.mark.models
def test_single_photo_with_sf3d(tmp_path):
    from garagesplat.backends import StableFast3D
    from garagesplat.pipeline import Reconstruction
    ok, why = StableFast3D.availability()
    if not ok:
        pytest.skip(why)
    rep = Reconstruction(tmp_path, "quick", "sf3d").run([("car", PHOTOS / "tesla_front_left.jpg")])
    assert rep.backend.startswith("Stable") and rep.memory["peak_process_gb"] < 13  # was 22.9 before staged evaluation
    assert rep.metrics["refined"]["iou"] > 0.9 and (tmp_path / "refined.glb").exists()


@pytest.mark.models
def test_photo_without_a_car(tmp_path):
    from PIL import Image

    from garagesplat.pipeline import Reconstruction
    Image.new("RGB", (800, 600), (90, 140, 90)).save(tmp_path / "field.jpg")
    with pytest.raises(ValueError, match="No vehicle"):
        Reconstruction(tmp_path / "out", "quick", "triposr").run([("field", tmp_path / "field.jpg")])
