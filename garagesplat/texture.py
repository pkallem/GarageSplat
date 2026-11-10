"""Photo-to-surface texturing with explicit provenance.

Every texel is classified as
  2 observed   a photo sees it directly,
  1 inferred   its mirror point is seen by a photo,
  0 uncertain  only the generative prior knows it.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .frame import MIRROR
from .pose import Pose
from .preprocess import PART_CLASSES, WORK, View
from .render import Scene

OBSERVED, INFERRED, UNCERTAIN = 2, 1, 0


@dataclass
class TexelMap:
    size: int
    rows: np.ndarray
    cols: np.ndarray
    face: np.ndarray
    bary: np.ndarray
    pos: np.ndarray
    nrm: np.ndarray


@dataclass
class Baked:
    color: np.ndarray  # (S,S,3) float sRGB
    provenance: np.ndarray  # (S,S) uint8
    labels: np.ndarray  # (S,S) int8 part label per texel, -1 empty
    gains: dict
    coverage: dict


def rasterise_uv(v, f, uv, nrm, size: int) -> TexelMap:
    """Find the surface point of each texel by shooting rays at the flattened mesh."""
    flat = Scene(np.column_stack([uv, np.zeros(len(uv))]), f)
    g = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(g, 1 - g)  # row 0 = v 1
    o = np.column_stack([x.ravel(), y.ravel(), np.ones(size * size)])
    face, _ = flat.cast(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
    hit = np.nonzero(face >= 0)[0]
    fi = face[hit]
    p = o[hit].copy()
    p[:, 2] = 0
    b = flat.bary(fi, p)
    pos = np.einsum("ij,ijk->ik", b, v[f[fi]])
    n = np.einsum("ij,ijk->ik", b, nrm[f[fi]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return TexelMap(size, hit // size, hit % size, fi, b, pos, n)


def _sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    m = (uv * WORK - 0.5).astype(np.float32)
    n = len(m)
    w = 4096  # cv2.remap wants a 2D map
    pad = (-n) % w
    mx = np.pad(m[:, 0], (0, pad)).reshape(-1, w)
    my = np.pad(m[:, 1], (0, pad)).reshape(-1, w)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, *img.shape[2:])[:n]


class Projector:
    """One photo prepared for lookups: colour bands, trust map and depth."""

    def __init__(self, scene: Scene, view: View, pose: Pose):
        self.cam, self.view = pose.camera, view
        r = scene.raster(self.cam, 768)
        depth = np.where(r["mask"], r["t"], 0).astype(np.float32)
        # distance (px) to the closest depth discontinuity or silhouette edge
        far = np.where(r["mask"], r["t"], 50).astype(np.float32)
        jump = cv2.dilate(far, np.ones((3, 3))) - cv2.erode(far, np.ones((3, 3))) > 0.06
        self.edge = distance_transform_edt(~jump).astype(np.float32)
        self.depth = cv2.resize(depth, (WORK, WORK), interpolation=cv2.INTER_NEAREST)
        self.edge = cv2.resize(self.edge, (WORK, WORK)) * WORK / 768
        self.inside = distance_transform_edt(view.alpha > 0.85).astype(np.float32)
        self.rgb = view.rgb
        a = (view.alpha > 0.5).astype(np.float32)
        s = 12.0
        den = cv2.GaussianBlur(a, (0, 0), s) + 1e-4
        low = cv2.GaussianBlur(view.rgb * a[..., None], (0, 0), s) / den[..., None]
        self.low, self.high = low.astype(np.float32), (view.rgb - low).astype(np.float32)
        self.eye, _ = self.cam.basis()

    def weights(self, pos: np.ndarray, nrm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(texel indices, uv, weight) of the points this photo sees."""
        d = self.eye - pos
        dist = np.linalg.norm(d, axis=1)
        cos = (d * nrm).sum(1) / dist
        idx = np.nonzero(cos > 0.12)[0]
        uv, _ = self.cam.project(pos[idx])
        ok = ((uv > 0.002) & (uv < 0.998)).all(1)
        idx, uv = idx[ok], uv[ok]
        px = np.minimum((uv * WORK).astype(int), WORK - 1)
        z = self.depth[px[:, 1], px[:, 0]]
        vis = (z > 0) & (np.abs(z - dist[idx]) < 0.012 + 0.02 * (1 - cos[idx]))
        inner = self.inside[px[:, 1], px[:, 0]]
        edge = self.edge[px[:, 1], px[:, 0]]
        w = np.clip((cos[idx] - 0.12) / 0.6, 0, 1) ** 2 * np.clip((inner - 2) / 10, 0, 1) * np.clip((edge - 1.5) / 8, 0, 1)
        keep = vis & (w > 1e-3)
        return idx[keep], uv[keep], w[keep] * (0.5 + 0.5 * self.view.quality.get("score", 1.0))


def _solve_gains(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_tex: int, n_views: int, anchor: int) -> np.ndarray:
    """Per-view RGB log-gains that make overlapping observations agree (robust least squares)."""
    log = np.full((n_views, n_tex, 3), np.nan, np.float32)
    for k, (idx, col, w) in enumerate(samples):
        good = w > 0.05
        log[k % n_views, idx[good]] = np.log(np.clip(col[good], 0.02, 1))
    A, b = [], []
    for i in range(n_views):
        for j in range(i + 1, n_views):
            d = log[i] - log[j]
            ok = np.isfinite(d).all(1)
            if ok.sum() < 300:
                continue
            m = np.median(d[ok], 0)
            wt = np.sqrt(min(ok.sum(), 20000) / 20000)
            row = np.zeros(n_views)
            row[i], row[j] = wt, -wt
            A.append(row)
            b.append(-m * wt)
    reg = np.eye(n_views) * 0.15
    reg[anchor, anchor] = 1.0
    A = np.vstack([*A, reg]) if A else reg
    b = np.vstack([*b, np.zeros((n_views, 3))]) if len(b) else np.zeros((n_views, 3))
    g = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.exp(np.clip(g, np.log(0.6), np.log(1.7)))


def _mirror_onto_surface(tm: TexelMap, reach: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Mirror points, snapped to the actual surface. The two sides of a reconstruction never match
    exactly, and an unsnapped point just below the skin would count as hidden from every photo."""
    P, N = tm.pos * MIRROR, tm.nrm * MIRROR
    pick = np.arange(0, len(P), max(1, len(P) // 300_000))
    d, j = cKDTree(tm.pos[pick]).query(P, workers=-1)
    j = pick[j]
    ok = (d < reach) & (np.einsum("ij,ij->i", tm.nrm[j], N) > 0.6)
    off = np.einsum("ij,ij->i", tm.pos[j] - P, tm.nrm[j])[:, None] * tm.nrm[j]  # along the normal only: keeps detail sharp
    return np.where(ok[:, None], P + off, P), np.where(ok[:, None], tm.nrm[j], N)


def bake(scene: Scene, tm: TexelMap, views: list[View], poses: list[Pose], prior_pts: np.ndarray, prior_rgb: np.ndarray,
         face_label: np.ndarray, primary: int) -> Baked:
    use = [i for i, p in enumerate(poses) if p.reliable]
    n = len(tm.pos)
    # generative prior: smooth nearest-neighbour lookup on the raw reconstruction
    dist, j = cKDTree(prior_pts).query(tm.pos, k=4)
    w = 1 / (dist + 1e-4)
    prior = (prior_rgb[j] * (w / w.sum(1, keepdims=True))[..., None]).sum(1).astype(np.float32)

    projs = [Projector(scene, views[i], poses[i]) for i in use]
    hits = []
    for mirrored in (False, True):
        P, N = _mirror_onto_surface(tm) if mirrored else (tm.pos, tm.nrm)
        for pr in projs:
            idx, uv, wt = pr.weights(P, N)
            hits.append((idx, uv, wt, pr, mirrored))
    gains = np.ones((len(use), 3))
    if len(use) > 1:
        sub = np.zeros(n, bool)
        sub[np.random.default_rng(0).choice(n, min(n, 200_000), replace=False)] = True
        remap = np.cumsum(sub) - 1
        smp = []
        for idx, uv, wt, pr, _ in hits:
            s = sub[idx]
            smp.append((remap[idx[s]], _sample(pr.low, uv[s]), wt[s]))
        # mirrored observations only matter where nothing better exists: feed them first
        order = smp[len(use):] + smp[: len(use)]
        gains = _solve_gains(order, int(sub.sum()), len(use), use.index(primary) if primary in use else 0)

    low, high = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
    wl, wh = np.zeros(n, np.float32), np.zeros(n, np.float32)
    direct = np.zeros(n, np.float32)
    for mirrored in (False, True):
        for k, (idx, uv, wt, pr, m) in enumerate(hits):
            if m != mirrored:
                continue
            g = gains[k % len(use)].astype(np.float32)
            scale = wt
            if mirrored:  # fades in only where direct evidence fades out
                scale = wt * np.clip(1 - direct[idx] / 0.08, 0, 1) * 0.5
            a, h = scale, scale**4  # broad blend for tone, near winner-takes-all for detail
            low[idx] += _sample(pr.low, uv) * g * a[:, None]
            high[idx] += _sample(pr.high, uv) * g * h[:, None]
            wl[idx] += a
            wh[idx] += h
        if not mirrored:
            direct = wl.copy()
    seen = wl > 1e-3
    col = prior.copy()
    if seen.any():
        fused = low / np.maximum(wl, 1e-6)[:, None] + high / np.maximum(wh, 1e-12)[:, None]
        # tone-match the prior to the photographs before joining the two
        ok = wl > 0.1
        if ok.sum() > 500:
            ratio = np.median(np.log(np.clip(low[ok] / wl[ok, None], 0.02, 1)) - np.log(np.clip(prior[ok], 0.02, 1)), 0)
            prior = np.clip(prior * np.exp(np.clip(ratio, -0.4, 0.4)), 0, 1)
        t = np.clip(wl / 0.05, 0, 1)[:, None]
        col = np.where(seen[:, None], fused * t + prior * (1 - t), prior)
    prov = np.where(direct > 0.03, OBSERVED, np.where(wl > 0.03, INFERRED, UNCERTAIN)).astype(np.uint8)

    # part label per texel: photos vote at pixel accuracy, the face label fills the rest
    lab = face_label[tm.face].copy()
    votes = np.zeros((n, len(PART_CLASSES)), np.float32)
    for idx, uv, wt, pr, m in hits:
        px = np.minimum((uv * WORK).astype(int), WORK - 1)
        l = pr.view.label_map()[px[:, 1], px[:, 0]]
        good = l >= 0
        np.add.at(votes, (idx[good], l[good]), wt[good] * (0.3 if m else 1.0))
    strong = votes.sum(1) > 0.05
    lab[strong] = votes[strong].argmax(1)

    S = tm.size
    img = np.zeros((S, S, 3), np.float32)
    img[tm.rows, tm.cols] = np.clip(col, 0, 1)
    filled = np.zeros((S, S), bool)
    filled[tm.rows, tm.cols] = True
    ii = distance_transform_edt(~filled, return_distances=False, return_indices=True)
    pm, lm = np.zeros((S, S), np.uint8), np.full((S, S), -1, np.int8)
    pm[tm.rows, tm.cols], lm[tm.rows, tm.cols] = prov, lab
    img, pm, lm = img[ii[0], ii[1]], pm[ii[0], ii[1]], lm[ii[0], ii[1]]
    return Baked(img, pm, lm, {views[i].name: gains[k].round(3).tolist() for k, i in enumerate(use)},
                 {"observed": float((prov == 2).mean()), "inferred": float((prov == 1).mean()), "uncertain": float((prov == 0).mean())})
