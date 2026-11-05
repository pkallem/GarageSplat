"""Vehicle parts on the mesh.

Photos and renders of the generated mesh go through the same part segmenter. Votes from real
photos outweigh votes from renders of the generative prior.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from . import vision
from .preprocess import PART_CLASSES, View, resolve_conflicts
from .render import Camera, Scene, shade

K = len(PART_CLASSES)
C = {n: i for i, n in enumerate(PART_CLASSES)}


def label_renders(scene: Scene, colors: np.ndarray, center=(0, 0, 0.3), size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Segment renders of the mesh itself. Returns (face label or -1, votes (F,K))."""
    cams = [Camera(az, 7.0, 0, 5.5, 26.0, target=center) for az in np.arange(0, 360, 45)]
    ims, masks = [], []
    for c in cams:
        im, m = shade(scene, c, size, colors, background=0.5)
        ims.append(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)))
        masks.append(m)
    votes = np.zeros((len(scene.f), K), np.float32)
    for c, m, ps in zip(cams, masks, vision.segment_parts(ims)):
        v = View("render", None, m.astype(np.float32), resolve_conflicts(ps), {}, "", None, 0)
        accumulate(votes, scene, c, v.label_map(), 1.0)
    return labels_from_votes(votes), votes


def accumulate(votes: np.ndarray, scene: Scene, cam: Camera, label_map: np.ndarray, weight: float) -> None:
    size = label_map.shape[0]
    r = scene.raster(cam, size)
    ok = r["mask"] & (label_map >= 0)
    np.add.at(votes, (r["face"][ok], label_map[ok]), weight)


def labels_from_votes(votes: np.ndarray) -> np.ndarray:
    return np.where(votes.sum(1) > 0, votes.argmax(1), -1).astype(np.int8)


def fill_labels(scene_v: np.ndarray, faces: np.ndarray, labels: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Nearest-neighbour fill for unseen faces, then majority smoothing."""
    from scipy.spatial import cKDTree
    c = scene_v[faces].mean(1)
    known = labels >= 0
    if not known.any():
        return np.zeros(len(faces), np.int8)
    out = labels.copy()
    out[~known] = labels[known][cKDTree(c[known]).query(c[~known])[1]] if (~known).any() else []
    nb = cKDTree(c).query(c, k=9)[1]
    for _ in range(rounds):
        cnt = np.stack([(out[nb] == k).sum(1) for k in range(K)], 1)
        out = cnt.argmax(1).astype(np.int8)
    return absorb_islands(scene_v, faces, out)


def absorb_islands(v: np.ndarray, f: np.ndarray, labels: np.ndarray, rounds: int = 4) -> np.ndarray:
    """Merge patches too small to be a real part into whatever surrounds them."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adj = trimesh.Trimesh(v, f, process=False).face_adjacency
    t = v[f]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    total, out = area.sum(), labels.copy()
    # paint and glass come in large sheets; lights, badges and mirrors are legitimately small
    limit = np.full(K, 0.0004)
    limit[[C["glass"], C["roof"]]] = 0.006
    limit[C["paint"]] = 0.012
    limit[C["bumper"]] = 0.004
    for _ in range(rounds):
        same = adj[out[adj[:, 0]] == out[adj[:, 1]]]
        n, comp = connected_components(coo_matrix((np.ones(len(same)), same.T), shape=(len(f),) * 2), directed=False)
        size = np.bincount(comp, area, n) / total
        small = size[comp] < limit[out]
        border = adj[out[adj[:, 0]] != out[adj[:, 1]]]
        votes = np.zeros((n, K))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(votes, (comp[border[:, a]], out[border[:, b]]), 1.0)
        ok = small & (votes.sum(1)[comp] > 0)
        if not ok.any():
            break
        out[ok] = votes.argmax(1)[comp[ok]]
    return out


def photo_labels(v: np.ndarray, f: np.ndarray, views: list[View], poses, prior: np.ndarray) -> np.ndarray:
    """Labels voted by photos (each photo also votes for the mirrored side), prior elsewhere."""
    from .frame import MIRROR
    scene = Scene(v, f)
    votes = np.zeros((len(f), K), np.float32)
    for view, p in zip(views, poses):
        if p.reliable:
            accumulate(votes, scene, p.camera, view.label_map()[::2, ::2], 1.0)
    direct = labels_from_votes(votes)
    from scipy.spatial import cKDTree
    c = v[f].mean(1)
    seen = direct >= 0
    out = np.where(seen, direct, prior)
    if seen.any() and (~seen).any():
        d, j = cKDTree(c[seen] * MIRROR).query(c[~seen])
        out[~seen] = np.where(d < 0.05, direct[seen][j], prior[~seen])
    return out.astype(np.int8)


def unify_roof(v: np.ndarray, f: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The flat top of the cabin is one panel. Cameras rarely see it, so its labels are mostly noise."""
    from .surface import taubin
    w = taubin(v, f, 40)
    t = w[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = t.mean(1)
    top = np.percentile(v[:, 2], 99.8)
    out = labels.copy()
    out[(c[:, 2] > 0.86 * top) & (n[:, 2] > 0.93)] = C["roof"]
    return absorb_islands(v, f, out)
