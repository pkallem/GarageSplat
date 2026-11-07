"""Wheels as constrained primitives.

Single-image priors fuse lumpy wheels into the body. Real wheels are circular, stand on the
ground, are equal in size and come in symmetric pairs, so all four are described by only five
numbers, fitted jointly to the wheel masks of every photo. The rim design is then rectified
from the most face-on photograph.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from .frame import LENGTH
from .pose import Pose
from .preprocess import PART_CLASSES, View

WHEEL = PART_CLASSES.index("wheel")
TREAD = 0.105  # tyre width / vehicle length * LENGTH, typical passenger car
N = 72


@dataclass
class WheelSet:
    x_front: float
    x_rear: float
    radius: float
    y_outer: float
    ground: float
    iou: float = 0.0
    baseline_iou: float = 0.0

    @property
    def width(self) -> float:
        return TREAD

    def centres(self) -> dict[str, np.ndarray]:
        z = self.ground + self.radius
        return {f"{a}_{s}": np.array([x, sy * self.y_outer, z])
                for a, x in (("front", self.x_front), ("rear", self.x_rear)) for s, sy in (("left", 1), ("right", -1))}

    def to_dict(self) -> dict:
        return asdict(self) | {"width": self.width, "centres": {k: v.tolist() for k, v in self.centres().items()}}


def _circle(c: np.ndarray, r: float, y: float) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, N, endpoint=False)
    return np.column_stack([c[0] + r * np.cos(a), np.full(N, y), c[2] + r * np.sin(a)])


def _hull(cam, c, r, size) -> np.ndarray:
    inner = c[1] - np.sign(c[1]) * TREAD
    uv, _ = cam.project(np.vstack([_circle(c, r, c[1]), _circle(c, r, inner)]))
    return cv2.convexHull((uv * size).astype(np.float32))[:, 0]


def _visible_side(cam, c) -> bool:
    eye, _ = cam.basis()
    return (eye[1] - c[1]) * np.sign(c[1]) > 0.15 * LENGTH


def _blobs(view: View, size: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    lab = cv2.resize((view.label_map() == WHEEL).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    n, comp, stats, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(lab, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return [(comp == k, cen[k], float(stats[k, cv2.CC_STAT_HEIGHT])) for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] > 90]


def fit(v: np.ndarray, views: list[View], poses: list[Pose], size: int = 384) -> WheelSet | None:
    """Joint fit; returns None when the photos do not support a confident answer."""
    half = float(np.percentile(np.abs(v[v[:, 2] < 0.12 * LENGTH][:, 1]), 97))
    ground = float(np.percentile(v[:, 2], 0.3))
    # 1. back-project every wheel seen from the side onto the body's side plane
    seen = []  # (x, z, radius, weight, camera, blob, body, side)
    for view, pose in zip(views, poses):
        if not pose.reliable:
            continue
        cam = pose.camera
        eye, R = cam.basis()
        body = cv2.resize(view.alpha, (size, size)) > 0.5
        s = np.sign(eye[1])
        if abs(eye[1]) - half < 0.12 * LENGTH:
            continue  # end view: only tread is visible
        for blob, cen, height in _blobs(view, size):
            u, w = cen / size
            d = np.array([(u - 0.5 - cam.cx) / cam.focal, -(w - 0.5 - cam.cy) / cam.focal, -1.0]) @ R
            t = (s * half - eye[1]) / d[1]
            p = eye + t * d
            if t <= 0 or abs(p[0]) > 0.5 * LENGTH or not 0 < p[2] - ground < 0.2 * LENGTH:
                continue  # e.g. the far-side wheel seen under the car
            seen.append((p[0], p[2], height / size / 2 * t / cam.focal, blob.sum(), cam, blob, body, s))
    # Assign axles by order along the car within each photo; a lone wheel goes by its position.
    axle = {}
    for cam_id in {id(q[4]) for q in seen}:
        idx = sorted((i for i, q in enumerate(seen) if id(q[4]) == cam_id), key=lambda i: -seen[i][0])
        if len(idx) >= 2 and seen[idx[0]][0] - seen[idx[-1]][0] > 0.3 * LENGTH:
            axle[idx[0]], axle[idx[-1]] = 0, 1
        else:
            big = max(idx, key=lambda i: seen[i][3])
            axle[big] = 0 if seen[big][0] > 0 else 1
    used = [(seen[i], a) for i, a in axle.items()]
    if not used:
        return None
    where = [[q[0] for q, a in used if a == k] for k in (0, 1)]
    outlines = [(p.camera, cv2.resize(v_.alpha, (size, size)) > 0.4) for v_, p in zip(views, poses) if p.reliable]
    outlines = [(c, cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) for c, m in outlines]

    def disc(cam, c, r):
        m = np.zeros((size, size), np.uint8)
        cv2.fillConvexPoly(m, np.round(_hull(cam, c, r, size) * 8).astype(np.int32), 1, shift=3)
        return m > 0

    # 2. joint refinement of the five parameters on mask overlap
    def overlap(x) -> float:
        out = []
        for q, a in used:
            m = disc(q[4], np.array([x[a], q[7] * x[3], x[4] + x[2]]), x[2])
            blob, body = q[5], q[6]
            inter = (m & blob).sum()
            hidden = (m & ~blob & body).sum()  # tyre tucked under the arch: weak evidence only
            out.append(inter / max(1, inter + (blob & ~m).sum() + (m & ~body).sum() + 0.35 * hidden))
        return float(np.average(out, weights=[np.sqrt(q[3]) for q, _ in used]))

    def spill(x) -> float:
        """Share of all four wheels that would stick out of the photographed outlines."""
        out = []
        for cam, body in outlines:
            for xa in (x[0], x[1]):
                for sy in (1, -1):
                    m = disc(cam, np.array([xa, sy * x[3], x[4] + x[2]]), x[2])
                    out.append((m & ~body).sum() / max(1, m.sum()))
        return float(np.mean(out))

    def prior(x) -> float:
        """Passenger-car proportions, deliberately loose (one sigma costs 0.01)."""
        z = ((x[0] - x[1]) / LENGTH - 0.61) / 0.04, (x[2] / LENGTH - 0.072) / 0.005, (x[4] - ground) / 0.03, (x[3] - half) / 0.05
        return 0.01 * sum(t * t for t in z)

    def cost(x):
        return 1 - overlap(x) + 1.5 * spill(x) + prior(x)

    r0 = 0.072 * LENGTH
    guess = [np.median(w) if w else None for w in where]
    if guess[0] is None: guess[0] = guess[1] + 0.61 * LENGTH
    if guess[1] is None: guess[1] = guess[0] - 0.61 * LENGTH
    starts = [guess, [guess[0], guess[0] - 0.61 * LENGTH], [guess[1] + 0.61 * LENGTH, guess[1]]]
    best = None
    for xf, xr in starts:
        x0 = np.array([xf, xr, r0, half, ground])
        sim = np.vstack([x0, x0 + np.diag([0.05, 0.05, 0.012, -0.03, 0.02])])
        r = minimize(cost, x0, method="Nelder-Mead", options={"initial_simplex": sim, "maxfev": 200, "xatol": 1e-3, "fatol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    out = WheelSet(*map(float, best.x), iou=overlap(best.x), baseline_iou=overlap(np.array([*guess, r0, half, ground])))
    wheelbase = (out.x_front - out.x_rear) / LENGTH
    return out if out.iou > 0.5 and spill(best.x) < 0.12 and 0.48 < wheelbase < 0.74 else None


def _recentre(view: View, cam, c: np.ndarray, r: float, size: int = 512) -> tuple[np.ndarray, float]:
    """Nudge one wheel disc onto its mask in one photo, so the rim texture is concentric."""
    lab = cv2.resize((view.label_map() == WHEEL).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    _, comp = cv2.connectedComponents(lab)
    uv = np.clip((cam.project(c[None])[0][0] * size).astype(int), 0, size - 1)
    blob = comp == comp[uv[1], uv[0]] if comp[uv[1], uv[0]] else lab > 0
    body = cv2.resize(view.alpha, (size, size)) > 0.5

    def cost(x):
        m = np.zeros((size, size), np.uint8)
        q = c + np.array([x[0], 0, x[1]])
        cv2.fillConvexPoly(m, np.round(_hull(cam, q, r * x[2], size) * 8).astype(np.int32), 1, shift=3)
        m = m > 0
        inter = (m & blob).sum()
        return 1 - inter / max(1, inter + (blob & ~m).sum() + (m & ~body).sum() + 0.35 * (m & ~blob & body).sum()) + 0.3 * (x[2] - 1) ** 2

    x0 = np.array([0, 0, 1.0])
    res = minimize(cost, x0, method="Nelder-Mead", options={"initial_simplex": np.vstack([x0, x0 + np.diag([0.03, 0.03, 0.06])]), "maxfev": 120})
    dx, dz, k = res.x
    return c + np.array([dx, 0, dz]), r * float(np.clip(k, 0.8, 1.25))


def rim_texture(ws: WheelSet, axle: str, views: list[View], poses: list[Pose], size: int = 512) -> tuple[np.ndarray, str] | None:
    """Rectified wheel face (tyre sidewall included), as seen from outside, nose to the right."""
    best = None
    for view, pose in zip(views, poses):
        if not pose.reliable:
            continue
        eye, _ = pose.camera.basis()
        for side, sy in (("left", 1), ("right", -1)):
            c = ws.centres()[f"{axle}_{side}"]
            d = eye - c
            facing = d[1] * sy / np.linalg.norm(d)
            px = pose.camera.focal * ws.radius / np.linalg.norm(d)
            if facing < 0.3:
                continue
            uv, _ = pose.camera.project(_circle(c, ws.radius * 0.97, c[1]))
            g = np.clip((uv * 1024).astype(int), 0, 1023)
            clear = (view.label_map()[g[:, 1], g[:, 0]] == WHEEL).mean()
            score = facing * px * (0.2 + clear)
            if best is None or score > best[0]:
                best = (score, view, pose, c, sy, side)
    if best is None:
        return None
    _, view, pose, c, sy, side = best
    c, radius = _recentre(view, pose.camera, c, ws.radius)
    g = (np.arange(size) + 0.5) / size * 2 - 1
    u, w = np.meshgrid(g, -g)
    # from outside on the left (+Y) the nose (+X) is on the image's left: flip so all sides share one layout
    pts = np.stack([c[0] + radius * u, np.full_like(u, c[1]), c[2] + radius * w], -1).reshape(-1, 3)
    uv, _ = pose.camera.project(pts)
    m = (uv * view.rgb.shape[0] - 0.5).astype(np.float32).reshape(size, size, 2)
    img = cv2.remap(view.rgb, m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.remap((view.label_map() == WHEEL).astype(np.float32), m[..., 0], m[..., 1], cv2.INTER_LINEAR)
    return _complete_disc(np.clip(img, 0, 1), lab > 0.5), f"{view.name} ({side} side)"


def _complete_disc(img: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Fill parts hidden by the arch: rotate visible tyre/rim pixels about the axle."""
    size = img.shape[0]
    g = np.arange(size) + 0.5 - size / 2
    x, y = np.meshgrid(g, g)
    r = np.hypot(x, y) / (size / 2)
    ok = ok & (r < 0.985)
    out = img.copy()
    need = ~ok & (r <= 1)
    M = lambda a: cv2.getRotationMatrix2D((size / 2, size / 2), a, 1)
    for ang in (180, 72, -72, 144, -144, 60, -60, 120, -120, 90, -90, 36, -36):
        if not need.any():
            break
        im2 = cv2.warpAffine(img, M(ang), (size, size), flags=cv2.INTER_LINEAR)
        ok2 = cv2.warpAffine(ok.astype(np.uint8), M(ang), (size, size), flags=cv2.INTER_NEAREST) > 0
        take = need & ok2
        out[take] = im2[take]
        need &= ~take
    if need.any():
        out[need] = 0.05
    ring = np.clip((r - 0.93) / 0.05, 0, 1)[..., None]  # outermost tread shoulder: plain rubber
    return (out * (1 - ring) + 0.045 * ring).astype(np.float32)


def rim_ratio(tex: np.ndarray) -> float:
    """Radius at which the tyre sidewall starts: strongest bright-to-dark step of the radial profile."""
    size = tex.shape[0]
    g = np.arange(size) + 0.5 - size / 2
    r = np.hypot(*np.meshgrid(g, g)) / (size / 2)
    lum = tex.mean(2)
    bins = np.linspace(0.5, 0.92, 43)
    prof = np.array([np.percentile(lum[(r >= a) & (r < a + 0.01)], 75) for a in bins])
    prof = np.convolve(prof, np.ones(3) / 3, "same")
    step = prof[:-5] - prof[5:]
    k = int(np.argmax(step[2:-2])) + 2
    return float(bins[k] + 0.025) if step[k] > 0.05 else 0.7


def wheel_mesh(ws: WheelSet, ratio: float, segments: int = 64) -> dict[str, np.ndarray]:
    """One wheel in local coordinates: axle along +Y (outside), centre of outer plane at origin.

    Returns vertices, normals, uv, faces and a per-face flag (0 rubber, 1 rim)."""
    R, W = ws.radius, ws.width
    rr = ratio * R
    # profile (radius, y): face centre -> rim lip -> sidewall bulge -> tread -> back
    prof = np.array([[0.0, -0.10 * W], [0.16 * R, -0.09 * W], [0.55 * rr, -0.17 * W], [0.93 * rr, -0.12 * W], [rr, -0.02 * W],
                     [rr * 1.02, -0.02 * W], [(rr + R) / 2, 0.03 * W], [0.95 * R, -0.05 * W], [0.99 * R, -0.13 * W], [R, -0.2 * W],
                     [R, -0.82 * W], [0.96 * R, -0.97 * W], [0.5 * R, -W], [0.0, -W]])
    kind = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    a = np.linspace(0, 2 * np.pi, segments + 1)
    V, UV, NRM, F, K = [], [], [], [], []
    for i, k in enumerate(kind):  # separate strips: hard edges where the profile bends
        p, q = prof[i], prof[i + 1]
        t = q - p
        n2 = np.array([-t[1], t[0]])  # rotate tangent: outward for this winding
        n2 = n2 / (np.linalg.norm(n2) + 1e-12)
        base = sum(len(x) for x in V)
        for rad, y in (p, q):
            V.append(np.column_stack([rad * np.cos(a), np.full_like(a, y), rad * np.sin(a)]))
            NRM.append(np.column_stack([n2[0] * np.cos(a), np.full_like(a, n2[1]), n2[0] * np.sin(a)]))
            uv = 0.5 + 0.5 * (rad / R) * np.column_stack([np.cos(a), np.sin(a)])
            if i >= 8:  # tread and back sample the plain rubber shoulder
                uv = 0.5 + 0.495 * np.column_stack([np.cos(a), np.sin(a)])
            UV.append(uv)
        m = segments + 1
        j = np.arange(segments)
        F.append(np.concatenate([np.column_stack([base + j, base + m + j, base + m + j + 1]),
                                 np.column_stack([base + j, base + m + j + 1, base + j + 1])]))
        K.append(np.full(2 * segments, k))
    v, n, f = np.concatenate(V), np.concatenate(NRM), np.concatenate(F)
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ok = np.linalg.norm(fn, axis=1) > 1e-12
    if (fn[ok] * n[f[ok, 0]]).sum() < 0:
        f = f[:, ::-1]
    return {"v": v, "n": n, "uv": np.concatenate(UV), "f": f[ok], "kind": np.concatenate(K)[ok]}


def carve(v: np.ndarray, f: np.ndarray, labels: np.ndarray, ws: WheelSet) -> np.ndarray:
    """Faces of the fused body that belong to the old wheels (to be removed)."""
    import trimesh
    c = v[f].mean(1)
    out = np.zeros(len(f), bool)
    for w in ws.centres().values():
        dx, dz = c[:, 0] - w[0], c[:, 2] - w[2]
        rad, side = np.hypot(dx, dz), c[:, 1] * np.sign(w[1])
        near = side > ws.y_outer - 1.5 * ws.width
        out |= near & (rad < ARCH * ws.radius)
        out |= near & (rad < 1.75 * ws.radius) & (labels == WHEEL)
        out |= near & (np.abs(dx) < ARCH * ws.radius) & (dz < -0.2 * ws.radius)
    # whatever is now a detached scrap goes too
    left = np.nonzero(~out)[0]
    for part in trimesh.graph.connected_components(trimesh.graph.face_adjacency(f[left]), nodes=np.arange(len(left)), min_len=1):
        if len(part) < 0.02 * len(left):
            out[left[part]] = True
    return out


ARCH = 1.1  # wheel arch radius relative to the tyre


def trim_arches(v: np.ndarray, f: np.ndarray, ws: WheelSet) -> np.ndarray:
    """Snap the ragged cut around each wheel onto a clean circular arch."""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    u, n = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(u[n == 1])
    out = v.copy()
    for w in ws.centres().values():
        p = v[rim]
        d = p[:, [0, 2]] - w[[0, 2]]
        r = np.linalg.norm(d, axis=1)
        near = (p[:, 1] * np.sign(w[1]) > ws.y_outer - 1.5 * ws.width) & (r < 1.75 * ws.radius) & (r > 0.9 * ARCH * ws.radius) & (d[:, 1] > -0.25 * ws.radius)
        i = rim[near]
        goal = w[[0, 2]] + d[near] / r[near, None] * ARCH * ws.radius
        out[i[:, None], [0, 2]] = goal
    return out


def wells(ws: WheelSet, half: float, segments: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Dark open cylinders behind each wheel so the carved arches never look through the body."""
    V, F, n = [], [], 0
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    for w in ws.centres().values():
        s = np.sign(w[1])
        R = 1.02 * ARCH * ws.radius
        y0, y1 = w[1] - s * 0.25 * ws.width, w[1] - s * 1.5 * ws.width
        ring = lambda y: np.column_stack([w[0] + R * np.cos(a), np.full(segments, y), np.maximum(w[2] + R * np.sin(a), ws.ground + 0.25 * ws.radius)])
        V.append(np.vstack([ring(y0), ring(y1), [[w[0], y1, w[2]]]]))
        j, k = np.arange(segments), (np.arange(segments) + 1) % segments
        F.append(np.vstack([np.column_stack([j, k, segments + k]), np.column_stack([j, segments + k, segments + j]),
                            np.column_stack([segments + j, segments + k, np.full(segments, 2 * segments)])]) + n)
        n += len(V[-1])
    return np.concatenate(V), np.concatenate(F)
