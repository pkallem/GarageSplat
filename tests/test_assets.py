import json
import zipfile

import numpy as np
import pytest
import trimesh
from PIL import Image

from garagesplat import materials
from garagesplat.customise import FINISHES, WHEEL_STYLES, Look, export_glb, export_obj, styled_albedo, wheel_face
from garagesplat.wheels import WheelSet


@pytest.fixture()
def project(tmp_path, toy_car):
    v, f, _ = toy_car
    S = 64
    base = np.array([0.8, 0.1, 0.1])
    Image.fromarray((np.ones((S, S, 3)) * base * 255).astype(np.uint8)).save(tmp_path / "albedo.png")
    mask = np.zeros((S, S, 3), np.uint8)
    mask[:, : S // 2, 0] = 255
    mask[:, S // 2 :, 1] = 255
    Image.fromarray(mask).save(tmp_path / "masks.png")
    for a in ("front", "rear"):
        Image.fromarray((wheel_face("mesh", 64) * 255).astype(np.uint8)).save(tmp_path / f"wheel_{a}.png")
    ws = WheelSet(0.6, -0.6, 0.145, 0.4, 0.0)
    n = v / np.linalg.norm(v, axis=1, keepdims=True)
    np.savez(tmp_path / "model.npz", v=v, n=n, uv=np.random.default_rng(0).random((len(v), 2)), f=f, mat=np.zeros(len(f), int), ratio_front=0.8, ratio_rear=0.8)
    (tmp_path / "model.json").write_text(json.dumps({"paint": base.tolist(), "wheels": ws.to_dict(), "metres": 2.25}))
    return tmp_path


def test_glb_is_standard_and_complete(project):
    s = trimesh.load(export_glb(project, project / "a.glb", Look()))
    names = set(s.graph.nodes)
    assert {"Body", "Wheel_front_left", "Wheel_rear_right"} <= names
    assert abs(s.extents[2] - 4.5) < 0.05  # length in metres along Z
    wheel = [n for n in s.graph.nodes_geometry if n.startswith("Wheel_front_left")][0]
    assert s.graph[wheel][0][0, 3] > 0  # vehicle's left is +X when it faces +Z


def test_ride_height_moves_body_not_wheels(project):
    a, b = (trimesh.load(export_glb(project, project / f"{i}.glb", Look(ride_height=h))) for i, h in enumerate((0, -0.05)))
    z = lambda s, n: s.graph[[k for k in s.graph.nodes_geometry if k.startswith(n)][0]][0][1, 3]
    assert np.isclose(z(b, "Body") - z(a, "Body"), -0.05) and np.isclose(z(a, "Wheel_front_left"), z(b, "Wheel_front_left"))


def test_edits_never_touch_the_original(project):
    before = {p.name: p.read_bytes() for p in project.iterdir()}
    export_glb(project, project / "x.glb", Look(paint="#0f3d7a", finish="matte", wheels="disc", tint=1, chrome_delete=True))
    assert all((project / k).read_bytes() == b for k, b in before.items())


def test_repaint_only_changes_paint(project):
    a, b = styled_albedo(project, Look()), styled_albedo(project, Look(paint="#0f3d7a"))
    assert np.allclose(b[:, 40:], a[:, 40:], atol=2 / 255)
    assert np.allclose(b[:, :24], np.array([15, 61, 122]) / 255, atol=0.03)


def test_repaint_keeps_shading():
    img = np.stack([np.full((4, 3), 0.8), np.full((4, 3), 0.4)]).astype(np.float32)
    out = materials.recolour(img, np.ones((2, 4)), np.full(3, 0.8, np.float32), np.array([0, 0, 1.0]))
    assert out[0, 0, 2] > out[1, 0, 2] > 0


def test_obj_zip(project):
    with zipfile.ZipFile(export_obj(project, project / "a.zip", Look(paint="#112233"))) as z:
        names = z.namelist()
        assert {"vehicle.obj", "vehicle.mtl"} <= set(names)
        mtl = z.read("vehicle.mtl").decode()
        used = {l.split()[1] for l in mtl.splitlines() if l.startswith("map_Kd")}
        assert used and used <= set(names)
        z.extractall(project / "obj")
    assert len(trimesh.load(project / "obj/vehicle.obj", force="mesh").faces) > 1000


@pytest.mark.parametrize("bad", [dict(paint="red"), dict(paint="#12345g"), dict(finish="x"), dict(wheels="../a")])
def test_look_validation(bad):
    with pytest.raises(ValueError):
        Look(**bad).validate()


def test_catalogue():
    assert all(wheel_face(s, 64).shape == (64, 64, 3) for s in WHEEL_STYLES[1:]) and "gloss" in FINISHES
