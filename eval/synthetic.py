"""Ground-truth benchmark: photos rendered from a known car (Khronos CarConcept, CC BY 4.0)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from garagesplat.frame import LENGTH
from garagesplat.render import Camera, Scene

DATA = Path(__file__).parent / "data"


def load_car() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(vertices, faces, face colour, face gloss) in the vehicle frame."""
    scene = trimesh.load(DATA / "CarConcept.glb")
    vs, fs, cs, gs, n = [], [], [], [], 0
    for node in scene.graph.nodes_geometry:
        T, name = scene.graph[node]
        g = scene.geometry[name]
        mat = g.visual.material
        c = np.array([0.6, 0.6, 0.6])
        if getattr(mat, "baseColorTexture", None) is not None and getattr(g.visual, "uv", None) is not None:
            tex = np.asarray(mat.baseColorTexture.convert("RGB"), np.float32) / 255
            uv = g.visual.uv[g.faces].mean(1) % 1
            col = tex[((1 - uv[:, 1]) * (tex.shape[0] - 1)).astype(int), (uv[:, 0] * (tex.shape[1] - 1)).astype(int)]
        else:
            if getattr(mat, "baseColorFactor", None) is not None:
                c = np.asarray(mat.baseColorFactor[:3], float) / 255
            col = np.tile(c, (len(g.faces), 1))
        label = f"{mat.name} {name} {node}".lower()
        if "glass" in label or "window" in label:  # tinted glazing instead of ray-traced transmission
            col = np.full((len(g.faces), 3), 0.10)
        elif "taillight" in label or "brake" in label and "light" in label:
            col = np.tile([0.75, 0.05, 0.04], (len(g.faces), 1))
        elif "light" in label:
            col = np.full((len(g.faces), 3), 0.92)
        v = trimesh.transform_points(g.vertices, T)
        vs.append(v); fs.append(g.faces + n); cs.append(col); n += len(v)
        rough = getattr(mat, "roughnessFactor", None)
        gs.append(np.full(len(g.faces), 1.0 if rough is None else 1 - rough))
    v, f = np.concatenate(vs), np.concatenate(fs)
    v = v[:, [2, 0, 1]]  # glTF Y-up, nose +Z -> nose +X, left +Y, up +Z
    lo, hi = v.min(0), v.max(0)
    v = (v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])) * LENGTH / (hi[0] - lo[0])
    return v, f, np.concatenate(cs), np.concatenate(gs)


def environment(d: np.ndarray) -> np.ndarray:
    """Procedural outdoor surroundings: bright sky, dark horizon band, mid-grey ground."""
    z = d[:, 2]
    sky = np.clip(0.55 + 0.6 * z, 0, 1.1)
    out = np.where(z > 0.06, sky, np.where(z > -0.02, 0.22, 0.38))
    return out[:, None] * np.array([0.97, 1.0, 1.04])


def photograph(car, cam: Camera, size: int = 1200) -> Image.Image:
    v, f, col, gloss = car
    scene, ss = Scene(v, f), 2
    n = size * ss
    r = scene.raster(cam, n)
    m = r["mask"]
    img = np.empty((n, n, 3), np.float32)
    img[:] = np.linspace(0.75, 0.5, n)[:, None, None] * np.array([0.93, 0.97, 1.0])  # plain backdrop
    fi, d = r["face"][m], r["dir"][m]
    tri = v[f[fi]]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    nrm *= -np.sign((nrm * d).sum(1, keepdims=True))
    ndv = -(nrm * d).sum(1, keepdims=True)
    refl = environment(d + 2 * ndv * nrm)
    diffuse = 0.45 + 0.4 * nrm[:, 2:3] + 0.15 * np.abs(nrm[:, :1])
    fres = (0.05 + 0.95 * (1 - ndv) ** 5) * np.clip(gloss[fi], 0.1, 1)[:, None]
    img[m] = np.clip(col[fi] ** 2.2 * diffuse * (1 - fres) + refl**2.2 * fres, 0, 1) ** (1 / 2.2)
    img = img.reshape(size, ss, size, ss, 3).mean((1, 3))
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def cameras(seed: int = 0) -> dict[str, Camera]:
    rng = np.random.default_rng(seed)
    out = {}
    for name, az in {"front_left": 38, "left": 90, "rear": 180, "rear_right": 222, "front": 0, "right": 270}.items():
        dist = rng.uniform(1.7, 2.8) * LENGTH
        fov = 2 * np.degrees(np.arctan(0.66 * LENGTH / dist))
        out[name] = Camera(az + rng.uniform(-7, 7), rng.uniform(2, 14), rng.uniform(-2, 2), dist, fov,
                           target=(0, 0, 0.15 * LENGTH))
    return out


def geometry_error(v, f, gt_v, gt_f, n: int = 30000) -> dict[str, float]:
    """Outer-surface error after similarity ICP, in % of vehicle length."""
    p = visible_surface(v, f, n)
    q = visible_surface(gt_v, gt_f, n)
    tree = cKDTree(q)
    runs = [_score(p, q, tree, flip) for flip in (False, True)]  # tolerate a front/rear swap
    return min(runs, key=lambda r: r["chamfer_pct"])


def _score(p, q, tree, flip) -> dict[str, float]:
    T = np.diag([-1.0, -1.0, 1.0, 1.0]) if flip else np.eye(4)
    for _ in range(30):
        x = trimesh.transform_points(p, T)
        d, j = tree.query(x)
        ok = d < np.percentile(d, 90)
        A, B = p[ok], q[j[ok]]
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        s = (S * np.diag(D)).sum() / ((A - ma) ** 2).sum()
        T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = mb - s * R @ ma
    x = trimesh.transform_points(p, T)
    a, b = tree.query(x)[0] / LENGTH, cKDTree(x).query(q)[0] / LENGTH
    prec, rec = (a < 0.01).mean(), (b < 0.01).mean()
    return {"chamfer_pct": 100 * (a.mean() + b.mean()) / 2, "f1_1pct": 2 * prec * rec / max(prec + rec, 1e-9),
            "accuracy_pct": 100 * a.mean(), "completeness_pct": 100 * b.mean(), "flipped": float(flip)}


def visible_surface(v, f, n) -> np.ndarray:
    """Points on the surface that can be seen from outside (ignores interiors of the CAD model)."""
    scene, pts = Scene(v, f), []
    for az in np.arange(0, 360, 30):
        for el in (4, 35):
            r = scene.raster(Camera(az, el, 0, 5.0, 30, target=(0, 0, 0.3)), 200)
            pts.append(r["pos"][r["mask"]])
    p = np.concatenate(pts)
    return p[np.random.default_rng(0).choice(len(p), min(n, len(p)), replace=False)]


def generate(folder: Path, seed: int = 0) -> tuple[tuple, dict[str, Path]]:
    folder.mkdir(parents=True, exist_ok=True)
    car, out = load_car(), {}
    for name, cam in cameras(seed).items():
        out[name] = folder / f"{name}.jpg"
        if not out[name].exists():
            photograph(car, cam).save(out[name], quality=93)
    return car, out


def slot(name: str) -> str:
    return name.replace("_", "-")
