import numpy as np

from garagesplat import semantics, surface, wheels
from garagesplat.frame import LENGTH, rectify_wheelbase
from garagesplat.preprocess import PART_CLASSES
from garagesplat.render import Camera, Scene

WHEEL = PART_CLASSES.index("wheel")


def test_projection_matches_raycast(toy_car):
    v, f, _ = toy_car
    cam = Camera(35, 12, 4, 5.5, 28, target=(0, 0, 0.3))
    r = Scene(v, f).raster(cam, 128)
    uv, depth = cam.project(r["pos"][r["mask"]])
    rows, cols = np.nonzero(r["mask"])
    assert len(rows) > 500 and (depth > 0).all()
    assert np.abs(uv * 128 - np.column_stack([cols, rows]) - 0.5).max() < 0.02


def test_camera_convention():
    eye, _ = Camera(90, 0, 0, 5, 30).basis()
    assert np.allclose(eye, [0, 5, 0], atol=1e-9)  # 90 degrees looks at the vehicle's left side


def test_rectify_equalises_wheels_and_levels():
    rng = np.random.default_rng(0)

    def disc(x, r, z):
        a, k = rng.uniform(0, 6.28, 400), np.sqrt(rng.uniform(0, 1, 400))
        return np.column_stack([x + r * k * np.cos(a), np.full(400, 0.4), z + r + r * k * np.sin(a)])

    v = np.vstack([disc(0.6, 0.18, 0.0), disc(-0.6, 0.12, 0.08), [[1, 0, 0.3], [-1, 0, 0.3]]])
    f = np.arange(798).reshape(-1, 3)
    out, info = rectify_wheelbase(v, f, np.full(len(f), WHEEL), WHEEL)
    span = lambda p: np.ptp(p[:, 0])
    before, after = span(v[:400]) / span(v[400:800]), span(out[:400]) / span(out[400:800])
    assert before > 1.4 and abs(after - 1) < 0.12
    assert abs(out[:400, 2].min() - out[400:800, 2].min()) < 0.02
    assert np.allclose(out[-2:, 0], [1, -1]) and info


def test_rectify_leaves_unlabelled_mesh_alone(toy_car):
    v, f, lab = toy_car
    out, info = rectify_wheelbase(v, f, lab, WHEEL)
    assert out is v and info == {}


def test_wheels_are_round_equal_and_grounded():
    ws = wheels.WheelSet(0.6, -0.62, 0.145, 0.4, 0.0)
    m = wheels.wheel_mesh(ws, 0.8)
    r = np.hypot(m["v"][:, 0], m["v"][:, 2])
    assert abs(r.max() - ws.radius) < 1e-6
    c = ws.centres()
    assert all(abs(p[2] - ws.radius) < 1e-9 for p in c.values())
    assert np.allclose(c["front_left"] * [1, -1, 1], c["front_right"])


def test_carve_only_touches_wheel_area(toy_car):
    v, f, lab = toy_car
    ws = wheels.WheelSet(0.6, -0.62, 0.145, 0.4, 0.05)
    gone = wheels.carve(v, f, lab, ws)
    c = v[f].mean(1)[gone]
    assert gone.any()
    assert (np.minimum(np.hypot(c[:, 0] - 0.6, c[:, 2] - 0.195), np.hypot(c[:, 0] + 0.62, c[:, 2] - 0.195)) < 2 * ws.radius).all()


def test_islands_are_absorbed(toy_car):
    v, f, lab = toy_car
    noisy = lab.copy()
    paint = np.nonzero(lab == PART_CLASSES.index("paint"))[0]
    noisy[paint[100]] = PART_CLASSES.index("glass")
    assert semantics.absorb_islands(v, f, noisy)[paint[100]] == PART_CLASSES.index("paint")


def test_panel_smoothing_reduces_ripple_without_shrinking(toy_car):
    v, f, _ = toy_car
    lab = np.zeros(len(f), np.int8)
    n = surface.vertex_normals(v, f)
    bumpy = v + n * (np.random.default_rng(0).normal(0, 0.004, len(v)))[:, None]
    out = surface.smooth_panels(bumpy, f, lab)
    err = lambda a: np.abs(((a - v) * n).sum(1)).mean()
    assert err(out) < err(bumpy)
    assert np.abs(np.ptp(out, 0) / np.ptp(v, 0) - 1).max() < 0.05


def test_length_constant():
    assert LENGTH == 2.0
