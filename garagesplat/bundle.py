"""Joint refinement of all cameras and the vehicle shape from silhouette contours.

"Bundle adjustment" where correspondences are occluding contours: every photo contour point is
matched to the nearest rendered contour point with a compatible normal, and a robust
Gauss-Newton step updates
  * 7 camera parameters per photo,
  * the vehicle's width/height relative to its length (with a weak automotive prior),
  * a left/right symmetric free-form deformation lattice (smooth, few degrees of freedom).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .frame import LENGTH
from .pose import Pose, iou, resize_mask
from .preprocess import PART_CLASSES, View
from .render import Camera, Scene

# Passenger-vehicle statistics relative to overall length: width incl. mirrors, height.
WIDTH_PRIOR, WIDTH_SIGMA = 0.42, 0.07
HEIGHT_PRIOR, HEIGHT_SIGMA = 0.31, 0.20


def stretch_length(v: np.ndarray) -> tuple[np.ndarray, float]:
    """Single-image priors foreshorten cars. Stretch length until width/length is plausible."""
    ext = np.ptp(v, axis=0)
    k = float(np.clip(ext[1] / ext[0] / WIDTH_PRIOR, 0.9, 1.9))
    if abs(k - 1) < 0.05:
        return v, 1.0
    out = v.copy()
    out[:, 1:] /= k  # equivalent to stretching x, but keeps LENGTH fixed
    return out, k


PROXY_FACES = 16000


def solve(v: np.ndarray, faces: np.ndarray, views: list[View], face_label: np.ndarray | None, iterations: int = 40, rounds: int = 2) -> tuple["Result", float]:
    """Pose every photo and fit the shape. Returns (result, chosen length stretch).

    The prior only *proposes* a length correction; the photographs decide. With one photo the
    silhouette cannot settle it, so the prior is trusted. With several, candidates are posed
    against all photos and the two best are taken through the full joint solve.
    """
    import fast_simplification

    from .pose import locate
    full = v
    if len(faces) > PROXY_FACES:  # silhouettes do not need 100k triangles
        lab = face_label
        old_centres = v[faces].mean(1)
        pv, pf = fast_simplification.simplify(v.astype(np.float32), faces.astype(np.int32), target_count=PROXY_FACES)
        v, faces = pv.astype(np.float64), pf.astype(np.int64)
        if lab is not None:
            face_label = lab[cKDTree(old_centres).query(v[faces].mean(1))[1]]
    stretched, k = stretch_length(v)
    cands = [(stretched, k)]
    if k != 1.0 and len(views) > 1:
        for power in (0.5, 0.0):
            w = v.copy()
            w[:, 1:] /= k**power
            cands.append((w, float(k**power)))

    def implausible(w) -> float:
        ext = np.ptp(w, axis=0)
        return 0.15 * float(np.log(ext[1] / ext[0] / WIDTH_PRIOR)) ** 2

    posed = []
    for w, kk in cands:
        scene = Scene(w, faces)
        poses = [locate(scene, view, face_label) for view in views]
        posed.append((float(np.mean([p.score for p in poses])) + implausible(w), w, poses, kk))
    posed.sort(key=lambda c: c[0])
    best = None
    for _, w, poses, kk in posed[:2]:
        r = adjust(w, faces, views, poses, face_label, iterations)
        value = max(r.history) - implausible(r.vertices)
        if best is None or value > best[0]:
            best = (value, r, kk)
    result, k = best[1], best[2]
    if face_label is not None and len(views) > 1 and rounds > 1:
        # Round two: the posed photos now label the mesh better than renders of the prior could.
        from .semantics import photo_labels
        w = v.copy()
        w[:, 1:] /= k
        lab = photo_labels(result.vertices, faces, views, result.poses, face_label)
        again = adjust(w, faces, views, result.poses, lab, iterations, lattice_from=0,
                       start=(result.scale_yz, result.controls))
        result = again
    rest = full.copy()
    rest[:, 1:] /= k
    result.vertices = result.warp(rest)
    return result, k


def _bspline(u: np.ndarray, n: int) -> np.ndarray:
    """Uniform cubic B-spline basis: (len(u), n) weights for u in [0,1]."""
    x = np.clip(u, 0, 1) * (n - 3)
    i = np.minimum(x.astype(int), n - 4)
    t = x - i
    w = np.stack([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3], 1) / 6
    out = np.zeros((len(u), n))
    for k in range(4):
        out[np.arange(len(u)), i + k] = w[:, k]
    return out


class Lattice:
    """Symmetric FFD: controls live on x, |y|, z, so both sides deform identically."""

    def __init__(self, v: np.ndarray, shape=(10, 5, 6)):
        self.shape = shape
        self.lo, self.hi = v.min(0) - 0.02, v.max(0) + 0.02
        self.ymax = max(abs(self.lo[1]), abs(self.hi[1]))
        nx, ny, nz = shape
        self.n = nx * ny * nz
        idx = np.arange(self.n).reshape(shape)
        rows = []
        for ax in range(3):  # second differences: penalise bending, allow stretch
            m = np.moveaxis(idx, ax, 0)
            for a, b, c in zip(m[:-2].ravel(), m[1:-1].ravel(), m[2:].ravel()):
                r = np.zeros(self.n)
                r[[a, b, c]] = 1, -2, 1
                rows.append(r)
        self.smooth = np.asarray(rows)

    def basis(self, x: np.ndarray) -> np.ndarray:
        s = (x - self.lo) / (self.hi - self.lo)
        bx, bz = _bspline(s[:, 0], self.shape[0]), _bspline(s[:, 2], self.shape[2])
        by = _bspline(np.abs(x[:, 1]) / self.ymax, self.shape[1])
        return np.einsum("ni,nj,nk->nijk", bx, by, bz).reshape(len(x), -1)

    @staticmethod
    def side(x: np.ndarray) -> np.ndarray:
        """Odd factor for lateral displacement: continuous and zero on the centre plane."""
        return np.tanh(x[:, 1] / 0.05)

    def displace(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        for part in np.array_split(np.arange(len(x)), max(1, len(x) // 20000)):
            q = self.basis(x[part]) @ d.reshape(-1, 3)
            q[:, 1] *= self.side(x[part])
            out[part] = q
        return out


# Contours used as correspondences: (part class or None for the silhouette, weight)
LAYERS = [(None, 1.0), ("wheel", 0.6), ("glass", 0.35), ("headlight", 0.2), ("taillight", 0.2)]


def _edges(mask: np.ndarray, sigma: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Boundary pixels of a mask with outward normals: (x, y, uv, normals)."""
    m = mask.astype(np.uint8)
    e = m & (cv2.erode(m, np.ones((3, 3), np.uint8), borderValue=1) == 0)
    y, x = np.nonzero(e)
    gy, gx = np.gradient(cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma))
    n = -np.stack([gx[y, x], gy[y, x]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return x, y, (np.stack([x, y], 1) + 0.5 + 0.5 * n) / m.shape[0], n


# Per-camera unknowns: azimuth, elevation, roll, log distance (at constant image size),
# log apparent size (focal/distance), principal point.
CAM_STEP = np.array([0.05, 0.05, 0.05, 0.01, 0.01, 1e-3, 1e-3])
CAM_LIMIT = np.array([5, 4, 2, 0.2, 0.08, 0.03, 0.03])


def _cam_vec(c: Camera) -> np.ndarray:
    return np.array([c.azimuth, c.elevation, c.roll, np.log(c.distance), np.log(c.focal / c.distance), c.cx, c.cy])


def _vec_cam(x: np.ndarray, ref: Camera) -> Camera:
    focal = np.exp(x[4] + x[3])
    return ref.with_(azimuth=float(x[0]), elevation=float(x[1]), roll=float(x[2]), distance=float(np.exp(x[3])),
                     fovy=float(2 * np.degrees(np.arctan(0.5 / focal))), cx=float(x[5]), cy=float(x[6]))


@dataclass
class Result:
    vertices: np.ndarray
    poses: list[Pose]
    scale_yz: np.ndarray
    history: list[float] = field(default_factory=list)
    lattice: "Lattice | None" = None
    controls: np.ndarray | None = None

    def warp(self, v: np.ndarray) -> np.ndarray:
        """Apply the recovered deformation to any vertices living in the rest shape's frame."""
        out = v * np.array([1.0, *self.scale_yz])
        return out + self.lattice.displace(v, self.controls) if self.controls.any() else out


def adjust(verts: np.ndarray, faces: np.ndarray, views: list[View], poses: list[Pose], face_label: np.ndarray | None = None,
           iterations: int = 30, lattice_from: int = 10, size: int = 192, lattice_shape=(10, 5, 6),
           stiffness: float = 0.01, start=None) -> Result:
    """Returns the best state seen, judged on silhouettes and part agreement of all usable views."""
    use = [i for i, p in enumerate(poses) if p.iou > 0.6]
    ref = {i: poses[i].camera for i in use}
    masks = {i: resize_mask(views[i].alpha, size) for i in use}
    layers = LAYERS if face_label is not None else LAYERS[:1]
    labels = {i: cv2.resize(views[i].label_map(), (size, size), interpolation=cv2.INTER_NEAREST) for i in use}
    targets = {}
    for i in use:
        for name, _ in layers:
            m = masks[i] if name is None else labels[i] == PART_CLASSES.index(name)
            if m.sum() > 12:
                targets[i, name] = _edges(m)[2:]
    lat = Lattice(verts, lattice_shape)
    S = stiffness * (0.02 * lat.smooth.T @ lat.smooth + 2e-3 * np.eye(lat.n))
    ext0 = np.ptp(verts, axis=0)

    def realise(state):
        cams, ls, d = state
        disp = lat.displace(verts, d) if d.any() else 0.0
        cur = verts * np.array([1.0, np.exp(ls[0]), np.exp(ls[1])]) + disp
        scene = Scene(cur, faces)
        rast = {i: scene.raster(_vec_cam(cams[i], ref[i]), size) for i in use}
        val = 0.0
        for i in use:
            v = iou(rast[i]["mask"], masks[i])
            if face_label is not None:
                both = rast[i]["mask"] & masks[i]
                fl = face_label[rast[i]["face"][both]]
                ok = fl >= 0
                v += 0.25 * float((fl[ok] == labels[i][both][ok]).mean()) if ok.any() else 0.0
            val += v / len(use)
        return cur, scene, rast, val

    state = ({i: _cam_vec(poses[i].camera) for i in use}, np.zeros(2), np.zeros(lat.n * 3))
    if start is not None:
        state = (state[0], np.log(start[0]), start[1].copy())
    cur, scene, rast, val = realise(state)
    best, hist, lam, stall = (val, state, cur), [val], 0.05, 0
    for it in range(iterations):
        cams, ls, d = state
        with_lat = it >= lattice_from
        nc, ng = 7 * len(use), 2
        N = nc + ng + (3 * lat.n if with_lat else 0)
        A, g = np.zeros((N, N)), np.zeros(N)
        gate = max(0.035, 0.06 * 0.95**it)  # stays wide: discarding far points would let them drift
        kernel = max(0.012, 0.025 * 0.93**it)
        for k, i in enumerate(use):
            cam = _vec_cam(cams[i], ref[i])
            for name, lw in layers:
                if (i, name) not in targets:
                    continue
                r = rast[i]
                m = r["mask"] if name is None else r["mask"] & (np.where(r["mask"], face_label[r["face"]], -1) == PART_CLASSES.index(name))
                if m.sum() < 12:
                    continue
                ex, ey, uv, en = _edges(m)
                tp, tn = targets[i, name]
                dist, j = cKDTree(np.hstack([uv, 0.04 * en])).query(np.hstack([tp, 0.04 * tn]))
                good = dist < gate
                if good.sum() < 8:
                    continue
                share = lw * good.sum() / max(len(tp), 60)
                j, q, n = j[good], tp[good], tn[good]
                face, pos = r["face"][ey[j], ex[j]], r["pos"][ey[j], ex[j]]
                x0 = np.einsum("ij,ijk->ik", scene.bary(face, pos), verts[faces[face]])
                res = ((uv[j] - q) * n).sum(1)
                w = share / len(j) / (1 + (res / kernel) ** 2)  # Cauchy
                J = np.zeros((len(j), N))
                p0, _ = cam.project(pos)
                for c in range(7):
                    x = cams[i].copy()
                    x[c] += CAM_STEP[c]
                    J[:, 7 * k + c] = ((_vec_cam(x, ref[i]).project(pos)[0] - p0) * n).sum(1) / CAM_STEP[c]
                h = 1e-3
                dp = [((cam.project(pos + h * e)[0] - p0) * n).sum(1) / h for e in np.eye(3)]
                J[:, nc], J[:, nc + 1] = dp[1] * x0[:, 1] * np.exp(ls[0]), dp[2] * x0[:, 2] * np.exp(ls[1])
                if with_lat:
                    B = lat.basis(x0)
                    J[:, nc + ng + 0 :: 3] = B * dp[0][:, None]
                    J[:, nc + ng + 1 :: 3] = B * (dp[1] * lat.side(x0))[:, None]
                    J[:, nc + ng + 2 :: 3] = B * dp[2][:, None]
                A += J.T @ (J * w[:, None])
                g += J.T @ (w * res)
            # Weak priors: level horizon, and photos taken from roughly 1.5 to 4 car lengths.
            az = cams[i][0]
            hint = views[i].azimuth_hint
            pull = az if hint is None else az - float(np.clip((az - hint + 180) % 360 - 180, -90, 90)) + float(
                np.clip((az - hint + 180) % 360 - 180, -8, 8))  # free within 8 degrees of the viewpoint estimate
            for c, wt, target in ((0, 4e-7 * views[i].hint_confidence, pull), (2, 1e-6, 0.0), (3, 3e-5, np.log(2.3 * LENGTH))):
                A[7 * k + c, 7 * k + c] += wt
                g[7 * k + c] += wt * (cams[i][c] - target)
        # Trust-region damping: moving any parameter by its limit costs as much as a ~1% image residual.
        diag = np.arange(nc + ng)
        A[diag, diag] += lam * 1e-4 / np.concatenate([np.tile(CAM_LIMIT, len(use)), [0.06, 0.06]]) ** 2
        ext = ext0 * np.array([1, np.exp(ls[0]), np.exp(ls[1])])
        for c, (prior, sig) in enumerate(((WIDTH_PRIOR, WIDTH_SIGMA), (HEIGHT_PRIOR, HEIGHT_SIGMA))):
            wt = 1e-5 / sig**2
            A[nc + c, nc + c] += wt
            g[nc + c] += wt * np.log(ext[1 + c] / LENGTH / prior)
        if with_lat:
            for ax in range(3):
                idx = nc + ng + ax + 3 * np.arange(lat.n)
                A[np.ix_(idx, idx)] += S + lam * 1e-3 * np.eye(lat.n)
                g[idx] += S @ d[ax::3]
        A[np.arange(N), np.arange(N)] += 1e-10
        step = -np.linalg.solve(A, g)
        cam_step = step[:nc].reshape(-1, 7)
        # shrink whole steps instead of clipping coordinates, which would break their coupling
        shrink = max(1.0, np.abs(cam_step / CAM_LIMIT).max(), np.abs(step[nc : nc + 2]).max() / 0.06,
                     np.abs(step[nc + ng :]).max() / 0.05 if with_lat else 0)
        step = step / shrink
        nd = d + step[nc + ng :] if with_lat else d
        trial = ({i: cams[i] + step[7 * k : 7 * k + 7] for k, i in enumerate(use)}, ls + step[nc : nc + 2], nd)
        for c in trial[0].values():
            c[1] = np.clip(c[1], -8, 60)
        t_cur, t_scene, t_rast, t_val = realise(trial)
        if t_val > val - 0.001:
            state, cur, scene, rast, val = trial, t_cur, t_scene, t_rast, t_val
            lam = max(lam / 2.5, 1e-3)
        else:
            lam = min(lam * 5, 1e3)
        hist.append(val)
        if val > best[0] + 2e-4:
            best, stall = (val, state, cur), 0
        elif with_lat:
            stall += 1
            if stall >= 7:
                break
    val, (bc, ls, d), cur = best
    scene = Scene(cur, faces)
    out = list(poses)
    for i in use:
        c = _vec_cam(bc[i], ref[i])
        v = iou(scene.raster(c, 256)["mask"], resize_mask(views[i].alpha, 256))
        out[i] = Pose(c, v, v > 0.85)
    return Result(cur, out, np.exp(ls), hist, lat, d)
