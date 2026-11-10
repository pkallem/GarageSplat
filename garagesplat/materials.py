"""Paint analysis, appearance clean-up and per-part PBR parameters."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .preprocess import PART_CLASSES
from .texture import UNCERTAIN

L = {n: i for i, n in enumerate(PART_CLASSES)}

# name -> glTF parameters. Surfaces keep their photographed colour; these control reflection only.
MATERIALS = {
    "Paint": dict(metallic=0.15, roughness=0.38, clearcoat=1.0, clearcoat_roughness=0.04),
    "Glass": dict(metallic=0.0, roughness=0.06, clearcoat=0.0, clearcoat_roughness=0.0),
    "Headlight": dict(metallic=0.1, roughness=0.12, clearcoat=1.0, clearcoat_roughness=0.02),
    "Taillight": dict(metallic=0.0, roughness=0.18, clearcoat=1.0, clearcoat_roughness=0.03),
    "Trim": dict(metallic=0.0, roughness=0.55, clearcoat=0.0, clearcoat_roughness=0.0),
    "Chrome": dict(metallic=0.9, roughness=0.14, clearcoat=0.0, clearcoat_roughness=0.0),
    "Fabric": dict(metallic=0.0, roughness=0.9, clearcoat=0.0, clearcoat_roughness=0.0),
    "Rubber": dict(metallic=0.0, roughness=0.92, clearcoat=0.0, clearcoat_roughness=0.0),
    "Alloy": dict(metallic=0.55, roughness=0.32, clearcoat=0.4, clearcoat_roughness=0.1),
    "Underbody": dict(metallic=0.0, roughness=1.0, clearcoat=0.0, clearcoat_roughness=0.0),
}
MATERIAL_NAMES = list(MATERIALS)


def lum(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


@dataclass
class Paint:
    color: np.ndarray  # sRGB base colour
    mask: np.ndarray  # (S,S) float, how much a texel is body paint
    chrome: np.ndarray  # (S,S) float


def analyse_paint(color: np.ndarray, labels: np.ndarray, prov: np.ndarray, tm) -> Paint:
    """Dominant body colour and a pixel-accurate paint mask."""
    c = color[tm.rows, tm.cols]
    lab, pv = labels[tm.rows, tm.cols], prov[tm.rows, tm.cols]
    sel = (lab == L["paint"]) & (pv != UNCERTAIN)
    if sel.sum() < 500:
        sel = lab == L["paint"]
    x = c[sel] if sel.any() else c
    x = x[np.random.default_rng(0).choice(len(x), min(len(x), 40000), replace=False)]
    # mode by mean shift in RGB: robust against reflections, gaps and trim
    base = np.median(x, 0)
    for bw in (0.25, 0.15, 0.1, 0.1, 0.1):
        w = np.exp(-((x - base) ** 2).sum(1) / (2 * bw**2))
        base = (x * w[:, None]).sum(0) / w.sum()
    S = tm.size
    paintable = np.isin(labels, [L["paint"], L["bumper"], L["mirror"], L["roof"], L["plate"]]) & (labels != L["plate"])
    chroma = lambda a: a / (a.sum(-1, keepdims=True) + 0.15)
    dc = np.linalg.norm(chroma(color) - chroma(base), axis=-1)
    dl = np.abs(np.log(lum(color) + 0.05) - np.log(float(lum(base)) + 0.05))
    soft = lambda d, a, b: np.clip((b - d) / (b - a), 0, 1)
    body = labels == L["paint"]
    # inside painted panels be generous (shadows, highlights); on bumpers, roof and mirrors demand the paint colour
    m = np.where(body, soft(dc, 0.10, 0.18) * soft(dl, 1.0, 1.7), soft(dc, 0.05, 0.10) * soft(dl, 0.45, 0.8))
    m = cv2.GaussianBlur((m * paintable).astype(np.float32), (0, 0), max(0.8, S / 2048))
    neutral = color.max(-1) - color.min(-1) < 0.12
    trim = np.isin(labels, [L["bumper"], L["mirror"], L["grille"]])
    # chrome: neutral, clearly different from the paint, with strong local contrast (it mirrors the scene)
    g = lum(color)
    local = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), S / 256) - cv2.GaussianBlur(g, (0, 0), S / 256) ** 2, 0))
    ch = (trim & neutral & (m < 0.3)).astype(np.float32) * np.clip((local - 0.05) / 0.08, 0, 1) * np.clip((g - 0.15) / 0.2, 0, 1)
    return Paint(base.astype(np.float32), m, cv2.GaussianBlur(ch, (0, 0), S / 1024))


def complete_unseen(color: np.ndarray, labels: np.ndarray, prov: np.ndarray, tm) -> np.ndarray:
    """Unobserved texels take the tone of the nearest photographed texels of the same part,
    keeping a little of the generative prior's structure."""
    out = color.copy()
    lab, pv, c = labels[tm.rows, tm.cols], prov[tm.rows, tm.cols], color[tm.rows, tm.cols]
    rng = np.random.default_rng(0)
    for k in np.unique(lab):
        if k < 0 or k == L["wheel"]:
            continue
        src, dst = np.nonzero((lab == k) & (pv != UNCERTAIN))[0], np.nonzero((lab == k) & (pv == UNCERTAIN))[0]
        if len(src) < 400 or not len(dst):
            continue
        s = rng.choice(src, min(len(src), 12000), replace=False)
        d, j = cKDTree(tm.pos[s]).query(tm.pos[dst], k=24)
        near = np.median(c[s][j], axis=1)
        if k == L["roof"]:  # one panel, one finish: glints at its edge must not spread inwards
            near = near * 0.15 + np.median(c[src], axis=0) * 0.85
        keep = 0.08 if k == L["roof"] else 0.25 if k in (L["paint"], L["bumper"], L["roof"], L["glass"]) else 0.7
        ref = lum(c[dst])[:, None] / max(float(np.median(lum(c[dst]))), 0.05)
        out[tm.rows[dst], tm.cols[dst]] = np.clip(near * (1 - keep + keep * np.clip(ref, 0.3, 1.5)), 0, 1)
    return out


def suppress_highlights(color: np.ndarray, paint: Paint, strength: float = 0.55) -> np.ndarray:
    """Compress reflections brighter than the paint. Darker detail (gaps, badges) is untouched."""
    y, yb = lum(color), float(lum(paint.color))
    ratio = np.maximum(y, 1e-3) / max(yb, 0.02)
    target = np.where(ratio > 1.05, 1.05 * (ratio / 1.05) ** (1 - strength), ratio)
    fixed = color * (target / ratio)[..., None]
    # bright reflections are also desaturated: pull their hue back to the paint
    t = np.clip((ratio - 1.2) / 2, 0, 0.6)[..., None]
    fixed = fixed * (1 - t) + paint.color * target[..., None] * t
    m = paint.mask[..., None]
    return np.clip(color * (1 - m) + fixed * m, 0, 1).astype(np.float32)


def recolour(color: np.ndarray, mask: np.ndarray, base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Repaint while keeping shading and panel gaps. The viewer's shader mirrors this function."""
    yb = float(lum(base))
    ratio = np.clip(1 + (lum(color) - yb) / max(yb, 0.35), 0.0, 1.35)[..., None]
    m = np.clip(mask, 0, 1)[..., None]
    return np.clip(color * (1 - m) + np.asarray(target, np.float32) * ratio * m, 0, 1)


def face_materials(labels: np.ndarray, paint: Paint, color: np.ndarray, tm, n_faces: int) -> np.ndarray:
    """Material index per face by texel vote."""
    lab, m, ch = labels[tm.rows, tm.cols], paint.mask[tm.rows, tm.cols], paint.chrome[tm.rows, tm.cols]
    M = {n: i for i, n in enumerate(MATERIAL_NAMES)}
    mat = np.full(len(lab), M["Paint"])
    mat[lab == L["glass"]] = M["Glass"]
    mat[lab == L["headlight"]] = M["Headlight"]
    mat[lab == L["taillight"]] = M["Taillight"]
    mat[lab == L["wheel"]] = M["Rubber"]
    mat[(lab == L["grille"]) | (lab == L["plate"])] = M["Trim"]
    off = np.isin(lab, [L["bumper"], L["mirror"]]) & (m < 0.4)
    mat[off] = M["Trim"]
    mat[(ch > 0.5) & ~np.isin(lab, [L["paint"], L["glass"]])] = M["Chrome"]
    roof = lab == L["roof"]
    if roof.any() and (m[roof] < 0.4).mean() > 0.5:  # not body colour: glass roof (dark, smooth) or fabric top
        c = color[tm.rows, tm.cols][roof]
        dark = np.median(lum(c)) < 0.2
        contrast = np.percentile(lum(c), 90) - np.percentile(lum(c), 10)
        mat[roof] = M["Glass"] if dark and contrast > 0.22 else M["Fabric"]
    votes = np.zeros((n_faces, len(MATERIAL_NAMES)), np.int32)
    np.add.at(votes, (tm.face, mat), 1)
    return np.where(votes.sum(1) > 0, votes.argmax(1), M["Paint"])
