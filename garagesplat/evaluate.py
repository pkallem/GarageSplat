"""Render-and-compare metrics used both for accept/reject decisions and for reporting."""
from __future__ import annotations

import cv2
import numpy as np

from .pose import Pose, iou, resize_mask
from .preprocess import View
from .render import Scene, shade


def silhouettes(scene: Scene, views: list[View], poses: list[Pose], labels: np.ndarray | None = None, size: int = 256) -> dict:
    ious, parts = [], []
    for v, p in zip(views, poses):
        if not p.reliable:
            continue
        r = scene.raster(p.camera, size)
        tgt = resize_mask(v.alpha, size)
        ious.append(iou(r["mask"], tgt))
        if labels is not None:
            lab = cv2.resize(v.label_map(), (size, size), interpolation=cv2.INTER_NEAREST)
            both = r["mask"] & (lab >= 0)
            parts.append(float((labels[r["face"][both]] == lab[both]).mean()) if both.any() else 0.0)
    out = {"iou": float(np.mean(ious)) if ious else 0.0}
    if parts:
        out["parts"] = float(np.mean(parts))
    return out


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    g = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma**2, g(b * b) - mb**2, g(a * b) - ma * mb
    s = ((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma**2 + mb**2 + 1e-4) * (va + vb + 9e-4))
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) > 0
    return float(s[m].mean()) if m.any() else 0.0


def appearance(render, view: View, pose: Pose, size: int = 384) -> dict:
    """`render(cam, size)` -> (rgb, mask). Gain-invariant so exposure does not dominate."""
    img, m = render(pose.camera, size)
    ref = cv2.resize(view.rgb, (size, size), interpolation=cv2.INTER_AREA)
    both = m & resize_mask(view.alpha, size)
    if both.sum() < 200:
        return {"psnr": 0.0, "ssim": 0.0}
    img = img.astype(np.float32)
    k = np.clip((ref[both].mean(0) + 1e-3) / (img[both].mean(0) + 1e-3), 0.6, 1.7)
    img = np.clip(img * k, 0, 1)
    mse = float(((img - ref)[both] ** 2).mean())
    gray = lambda x: cv2.cvtColor(np.where(both[..., None], x, 0.5).astype(np.float32), cv2.COLOR_RGB2GRAY)
    return {"psnr": float(-10 * np.log10(max(mse, 1e-6))), "ssim": ssim(gray(img), gray(ref), both)}


def mean_appearance(render, views, poses) -> dict:
    rs = [appearance(render, v, p) for v, p in zip(views, poses) if p.reliable]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} if rs else {"psnr": 0.0, "ssim": 0.0}


def textured(scene: Scene, uv, tex):
    return lambda cam, size: shade(scene, cam, size, uv=uv, texture=tex)


def coloured(scene: Scene, colors):
    return lambda cam, size: shade(scene, cam, size, colors)
