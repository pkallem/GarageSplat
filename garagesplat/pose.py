"""Camera estimation by analysis-by-synthesis on silhouettes and part labels.

Search space per photo: azimuth, elevation, roll and distance (perspective strength).
Focal length and principal point are solved in closed form by aligning bounding boxes.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from .frame import LENGTH
from .preprocess import View
from .render import Camera, Scene

CENTER = (0.0, 0.0, 0.16 * LENGTH)


@dataclass
class Pose:
    camera: Camera
    iou: float
    reliable: bool
    score: float = 0.0


def resize_mask(alpha: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA) > 0.5


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def _bbox(m: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / m.shape[0]


def fit_frame(verts: np.ndarray, cam: Camera, box: np.ndarray) -> Camera:
    """Solve focal length and principal point so the projected extent matches `box`."""
    cam = cam.with_(cx=0.0, cy=0.0)
    uv, _ = cam.project(verts)
    lo, hi = uv.min(0), uv.max(0)
    k = np.sqrt(((box[2] - box[0]) / (hi[0] - lo[0])) * ((box[3] - box[1]) / (hi[1] - lo[1])))
    fovy = 2 * np.degrees(np.arctan(np.tan(np.radians(cam.fovy) / 2) / k))
    c = (lo + hi) / 2 - 0.5
    b = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) - 0.5
    return cam.with_(fovy=float(fovy), cx=float(b[0] - c[0] * k), cy=float(b[1] - c[1] * k))


def _angdiff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def locate(scene: Scene, view: View, face_label: np.ndarray | None = None) -> Pose:
    """Fit with the viewpoint hint; if that explains the photo poorly, search all directions."""
    a = fit_pose(scene, view, view.azimuth_hint, view.hint_confidence, face_label)
    if view.guided or view.azimuth_hint is None or not 0.25 <= view.hint_confidence < 0.7 or a.score < 0.16:
        return a
    b = fit_pose(scene, view, None, 0.0, face_label)
    return b if b.score < a.score - 0.03 else a


def fit_pose(scene: Scene, view: View, hint: float | None, hint_conf: float, face_label: np.ndarray | None = None) -> Pose:
    hull = scene.v[np.linspace(0, len(scene.v) - 1, min(len(scene.v), 6000)).astype(int)]
    size = 64
    tgt = resize_mask(view.alpha, size)
    box = _bbox(resize_mask(view.alpha, 512))
    if hint is None:
        hint_conf = 0.0
    window = 180 if hint_conf < 0.25 else 48
    labels = view.label_map() if face_label is not None else None

    def make(p) -> Camera:
        return fit_frame(hull, Camera(p[0], p[1], p[2], float(np.exp(p[3])), 40.0, target=CENTER), box)

    def evaluate(p, size, tgt, lab=None) -> float:
        cam = make(p)
        r = scene.raster(cam, size)
        c = 1 - iou(r["mask"], tgt)
        if lab is not None:  # part agreement disambiguates front/rear and pins azimuth
            both = r["mask"] & (lab >= 0)
            fl = face_label[r["face"][both]]
            known = fl >= 0
            if known.sum() > 30:
                c += 0.5 * float((fl[known] != lab[both][known]).mean())
        el, roll = p[1], p[2]
        return c + 1e-4 * roll**2 + 2e-3 * max(0, -2 - el) ** 2 + 2e-3 * max(0, el - 45)

    # nearest-neighbour label map at low resolution
    def lab_at(s):
        return None if labels is None else cv2.resize(labels, (s, s), interpolation=cv2.INTER_NEAREST)

    base = hint if hint is not None else 0.0
    cands = []
    l64 = lab_at(size)
    for daz in np.arange(-window, window + (0 if window == 180 else 1), 8.0):
        for el in (2.0, 9.0, 20.0):
            for dist in (1.6 * LENGTH, 3.0 * LENGTH):
                p = np.array([base + daz, el, 0.0, np.log(dist)])
                cands.append((evaluate(p, size, tgt, l64) + 0.002 * hint_conf * max(0.0, abs(daz) - 8), p))
    cands.sort(key=lambda c: c[0])
    picked: list[np.ndarray] = []
    for _, p in cands:  # keep diverse starts
        if all(_angdiff(p[0], q[0]) > 14 or abs(p[3] - q[3]) > 0.3 for q in picked):
            picked.append(p)
        if len(picked) == 4:
            break
    step = np.array([5.0, 4.0, 1.5, 0.25])
    best = None
    t128, l128 = resize_mask(view.alpha, 128), lab_at(128)
    for p in picked:
        sim = np.vstack([p, *(p + np.eye(4)[i] * step[i] for i in range(4))])
        r = minimize(evaluate, p, args=(size, tgt, l64), method="Nelder-Mead",
                     options={"initial_simplex": sim, "maxfev": 110, "xatol": 0.05, "fatol": 1e-4})
        c = evaluate(r.x, 128, t128, l128) + 0.002 * hint_conf * max(0.0, _angdiff(r.x[0], base) - 8)
        if best is None or c < best[0]:
            best = (c, r.x)
    cam = make(best[1])
    val = iou(scene.raster(cam, 256)["mask"], resize_mask(view.alpha, 256))
    return Pose(cam, val, val > 0.80, float(best[0]))
