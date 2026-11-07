"""Mesh finishing: polygon budget, evidence-weighted symmetry, smoothing, UV atlas."""
from __future__ import annotations

import fast_simplification
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from .frame import MIRROR
from .pose import Pose
from .render import Scene


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    t = v[f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def simplify(v, f, target: int) -> tuple[np.ndarray, np.ndarray]:
    if len(f) <= target:
        return v, f
    a, b = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=target, agg=4)
    return a.astype(np.float64), b.astype(np.int64)


def laplacian_operator(n: int, f: np.ndarray):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    A.data[:] = 1
    return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def taubin(v: np.ndarray, f: np.ndarray, rounds: int = 8, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    L = laplacian_operator(len(v), f)
    for _ in range(rounds):
        v = v + lam * (L @ v - v)
        v = v + mu * (L @ v - v)
    return v


def observed_score(scene: Scene, pts: np.ndarray, nrm: np.ndarray, poses: list[Pose]) -> np.ndarray:
    """0..1: how well each surface point is seen by any reliable photo (facing ratio, visibility)."""
    best = np.zeros(len(pts))
    for p in poses:
        if not p.reliable:
            continue
        eye, _ = p.camera.basis()
        d = eye - pts
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        d /= dist
        facing = (d * nrm).sum(1)
        idx = np.nonzero(facing > 0.1)[0]
        _, t = scene.cast(pts[idx] + nrm[idx] * 0.004 + d[idx] * 0.004, d[idx])
        idx = idx[~np.isfinite(t)]
        best[idx] = np.maximum(best[idx], facing[idx])
    return best


def symmetrise(v: np.ndarray, f: np.ndarray, poses: list[Pose], strength: float = 1.0) -> tuple[np.ndarray, float]:
    """Copy geometry from the photographed side onto the unseen side.

    Only acts where the mirror point is clearly better observed, so asymmetries that a photo
    actually shows are preserved. Returns (vertices, share of vertices changed)."""
    n = vertex_normals(v, f)
    scene = Scene(v, f)
    own = observed_score(scene, v, n, poses)
    mv, mn = v * MIRROR, n * MIRROR
    dist, j = cKDTree(mv).query(v, k=6)
    ok = (np.einsum("ij,ikj->ik", n, mn[j]) > 0.5) & (dist < 0.08)
    w = np.where(ok, 1 / (dist + 1e-3) ** 2, 0)
    tot = w.sum(1)
    w /= np.maximum(tot, 1e-12)[:, None]
    offs = ((mv[j] - v[:, None]) * mn[j]).sum(2, keepdims=True) * mn[j]  # point to plane
    move = (offs * w[..., None]).sum(1)
    other = (own[j] * w).sum(1)
    gain = np.clip((other - own) * 2.0, 0, 1) * (tot > 0) * strength
    L = laplacian_operator(len(v), f)
    for _ in range(12):
        gain = L @ gain
        move = 0.5 * move + 0.5 * (L @ move)
    return v + move * gain[:, None], float((gain > 0.2).mean())


def unwrap(v: np.ndarray, f: np.ndarray, resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(source vertex of each new vertex, faces, uv)."""
    import xatlas
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32), vertex_normals(v, f).astype(np.float32))
    co = xatlas.ChartOptions()
    co.max_iterations, co.max_cost, co.normal_deviation_weight = 1, 4.0, 1.0
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bilinear, po.bruteForce = resolution, 4, True, False
    atlas.generate(co, po)
    vm, idx, uv = atlas[0]
    return vm.astype(np.int64), idx.astype(np.int64), uv.astype(np.float64)


def smooth_panels(v: np.ndarray, f: np.ndarray, labels: np.ndarray, rounds: int = 25) -> np.ndarray:
    """Body surface continuity: strong smoothing inside panels and glass, none across part borders,
    creases or small parts, so lights, grille and mirrors keep their shape."""
    from .preprocess import PART_CLASSES
    big = np.isin(labels, [PART_CLASSES.index(k) for k in ("paint", "glass", "roof", "bumper")])
    n = len(v)
    lab = np.full(n, -1)
    mixed = np.zeros(n, bool)
    for k in range(3):
        cur = lab[f[:, k]]
        clash = (cur >= 0) & (cur != labels)
        mixed[f[clash, k]] = True
        lab[f[:, k]] = labels
    for k in range(3):
        mixed[f[lab[f[:, k]] != labels, k]] = True
    allowed = np.zeros(n)
    allowed[np.unique(f[big])] = 1.0
    allowed[mixed] = 0.25
    # curvature gate: keep real creases
    L = laplacian_operator(n, f)
    nr = vertex_normals(taubin(v, f, 6), f)
    bend = 1 - (nr * (L @ nr)).sum(1)
    allowed *= np.clip((0.06 - bend) / 0.05, 0.1, 1)
    allowed = (0.5 * allowed + 0.5 * (L @ allowed))[:, None]
    out = v.copy()
    for _ in range(rounds):
        out = out + 0.5 * allowed * (L @ out - out)
        out = out - 0.52 * allowed * (L @ out - out)
    return out
