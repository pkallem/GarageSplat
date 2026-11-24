import numpy as np
import pytest

from garagesplat.pose import Pose
from garagesplat.preprocess import View
from garagesplat.refine import Action, Model, improve, judges, measure, parse, propose_from_metrics
from garagesplat.render import Camera, Scene
from garagesplat.vision import PartMask


def photo(name, v, f, cam, size=1024):
    m = Scene(v, f).raster(cam, size)["mask"]
    return View(name, np.full((size, size, 3), 0.5, np.float32), m.astype(np.float32), [PartMask("paint", 1.0, m)], {"score": 1}, name, cam.azimuth, 1.0)


@pytest.fixture(scope="module")
def setup(toy_car):
    v, f, lab = toy_car
    cams = [Camera(a, 10, 0, 6, 28, target=(0, 0, 0.35)) for a in (40, 90, 220)]
    views = [photo(str(i), v, f, c) for i, c in enumerate(cams)]
    return v, f, np.zeros_like(lab), cams, views


def test_shifted_camera_is_recovered(setup):
    v, f, lab, cams, views = setup
    poses = [Pose(c, 1, True, 0) for c in cams]
    poses[1] = Pose(cams[1].with_(cx=0.015, roll=1.5), 1, True, 0)
    m = Model(v, f, lab, poses)
    m2, log = improve(m, views, lambda x, t: [Action("realign_photo", "1")] if not t else [])
    assert log[0]["accepted"] and measure(m2, views)["iou"] > measure(m, views)["iou"] + 0.005


def test_harmful_edit_is_rejected(setup, monkeypatch):
    from garagesplat import refine
    v, f, lab, cams, views = setup
    m = Model(v, f, lab, [Pose(c, 1, True, 0) for c in cams])
    monkeypatch.setitem(refine.TOOLS, "smooth_part", (lambda m, views, t: Model(m.v * 0.9, m.f, m.labels, m.poses), "part", ""))
    m2, log = improve(m, views, lambda x, t: [Action("smooth_part", "paint")] if not t else [])
    assert not log[0]["accepted"] and m2.v is m.v


def test_outline_edits_are_judged_by_other_photos(setup):
    v, f, lab, cams, views = setup
    m = Model(v, f, lab, [Pose(c, 1, True, 0) for c in cams])
    _, panel = judges(m, views, Action("fit_outline", "1"))
    assert [p.name for p in panel] == ["0", "2"]
    one = Model(v, f, lab, m.poses[:1])
    assert judges(one, views[:1], Action("fit_outline", "0")) is None


def test_metric_proposals_skip_what_was_tried(setup):
    v, f, lab, cams, views = setup
    m = Model(v * [1, 1, 0.9], f, lab, [Pose(c, 1, True, 0) for c in cams])
    first = propose_from_metrics(m, views, set())
    assert first and first[0] not in propose_from_metrics(m, views, {first[0]})


@pytest.mark.parametrize("reply,ok", [
    ('{"tool": "smooth_part", "part": "paint"}', Action("smooth_part", "paint", "vision model")),
    ('```json\n{"tool": "fit_outline", "part": "x"}\n```', Action("fit_outline", "left", "vision model")),
    ('{"tool": "smooth_part", "part": "engine"}', None), ('{"tool": "rm -rf"}', None), ('{"tool": ["fit_outline"]}', None), ("no idea", None), ('{"tool": ', None)])
def test_model_replies_are_untrusted(reply, ok):
    assert parse(reply, "left") == ok
