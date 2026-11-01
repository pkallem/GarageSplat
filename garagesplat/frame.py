"""Vehicle coordinate frame and mesh hygiene.

Vehicle frame: +X = nose, +Y = the vehicle's left side, +Z = up, tyres on z = 0,
centred in x/y, overall length = LENGTH units.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

LENGTH = 2.0
MIRROR = np.array([1.0, -1.0, 1.0])


def clean(vertices: np.ndarray, faces: np.ndarray, attrs: np.ndarray, min_share: float = 0.03):
    """Drop floating fragments (small components) and degenerate faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(vertices),) * 2), directed=False)
    fl = lab[faces[:, 0]]
    count = np.bincount(fl)
    keep = count[fl] >= min_share * len(faces)
    removed = int((count > 0).sum() - (count[count > 0] >= min_share * len(faces)).sum())
    f = faces[keep]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used, inv = np.unique(f, return_inverse=True)
    return vertices[used], inv.reshape(-1, 3), attrs[used], removed


def rotz(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def sample_surface(v: np.ndarray, f: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return trimesh.sample.sample_surface(trimesh.Trimesh(v, f, process=False), n, seed=seed)


def symmetry_yaw(v: np.ndarray, f: np.ndarray, guess: float, window: float) -> tuple[float, float]:
    """Yaw (deg) of the nose direction such that the lateral mirror fits best, near `guess`.
    Returns (yaw, residual relative to vehicle length)."""
    p, _ = sample_surface(v, f, 4000)

    def cost(yaw: float) -> float:
        q = p @ rotz(yaw)  # world -> vehicle: rotate by -yaw
        ext = np.ptp(q, axis=0)
        y0 = np.median(q[:, 1])
        best = np.inf
        tree = cKDTree(q)
        for off in (0.0, (q[:, 1].max() + q[:, 1].min()) / 2 - y0):
            m = q.copy()
            m[:, 1] = 2 * (y0 + off) - m[:, 1]
            d = np.minimum(tree.query(m[::3])[0], 0.08 * ext[0]).mean()
            best = min(best, d)
        return best / max(ext[0], 1e-6) + (0.2 if ext[1] > ext[0] else 0.0)  # a car is longer than wide

    coarse = np.arange(guess - window, guess + window + 0.1, 5.0)
    y = coarse[int(np.argmin([cost(a) for a in coarse]))]
    fine = np.arange(y - 5, y + 5.1, 1.0)
    costs = [cost(a) for a in fine]
    k = int(np.argmin(costs))
    return float(fine[k]), float(costs[k])


def to_vehicle_frame(v: np.ndarray, yaw: float) -> tuple[np.ndarray, dict]:
    q = v @ rotz(yaw)
    lo, hi = np.percentile(q, 0.05, axis=0), np.percentile(q, 99.95, axis=0)
    s = LENGTH / (hi[0] - lo[0])
    t = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return (q - t) * s, {"yaw": yaw, "scale": float(s), "offset": t.tolist()}


def rectify_wheelbase(v: np.ndarray, f: np.ndarray, labels: np.ndarray, wheel: int) -> tuple[np.ndarray, dict]:
    """Undo the wedge that single-image priors give a car seen from one end.

    Front and rear wheels are the same size and stand on the same ground. The length axis is
    remapped smoothly (x + a(1 - x^2), ends fixed) until both appear equally long, and the
    body is sheared until both touch the ground at the same height.
    """
    pts = v[np.unique(f[labels == wheel])] if (labels == wheel).any() else np.empty((0, 3))
    half = LENGTH / 2
    fr, re = pts[pts[:, 0] > 0.15 * half], pts[pts[:, 0] < -0.15 * half]
    if len(fr) < 60 or len(re) < 60:
        return v, {}
    span = lambda p: np.percentile(p[:, 0], [4, 96])
    (f0, f1), (r0, r1) = span(fr), span(re)
    wf, wr, xf, xr = f1 - f0, r1 - r0, (f0 + f1) / 2, (r0 + r1) / 2
    if not (0.08 < wf / LENGTH < 0.35 and 0.05 < wr / LENGTH < 0.35):
        return v, {}
    a = float(np.clip((wf - wr) / (2 * (wf * xf - wr * xr) + 1e-9) * half, -0.3, 0.3))
    slope = (np.percentile(fr[:, 2], 2) - np.percentile(re[:, 2], 2)) / (xf - xr)
    slope = float(np.clip(slope, -0.12, 0.12))
    out = v.copy()
    out[:, 2] -= slope * v[:, 0]
    out[:, 0] = v[:, 0] + a * (1 - np.clip(v[:, 0] / half, -1, 1) ** 2)
    return out, {"remap": round(a, 3), "slope": round(slope, 3), "wheel_ratio": round(float(wf / wr), 2)}
