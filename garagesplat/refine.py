"""Render -> compare -> propose -> execute -> re-measure -> keep only if better.

Proposals come from measured residuals or from a small local vision-language model. Neither can
touch the model directly: they may only name one of `TOOLS`. An edit fitted to one photo is judged
on the *other* photos. Judging it on the photo it was fitted to raises the score while making the
real shape worse (measured in docs/RESEARCH.md).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from . import surface
from .evaluate import silhouettes
from .frame import LENGTH
from .pose import Pose, iou, resize_mask
from .preprocess import PART_CLASSES, View
from .render import Scene, shade

SIZE = 256


@dataclass
class Model:
    v: np.ndarray
    f: np.ndarray
    labels: np.ndarray
    poses: list[Pose]


@dataclass(frozen=True)
class Action:
    tool: str
    target: str  # photo name or part name
    source: str = "metrics"


# -- tools -------------------------------------------------------------------------------------
def fit_outline(m: Model, views: list[View], target: str) -> Model:
    """Move the surface near one photo's outline onto it, falling off smoothly, on both sides."""
    i = next(k for k, v in enumerate(views) if v.name == target)
    cam = m.poses[i].camera
    size = 512
    photo = resize_mask(views[i].alpha, size)
    mine = Scene(m.v, m.f).raster(cam, size)["mask"]
    dist = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 5)
    sd_photo, sd_mine = dist(photo) - dist(~photo), dist(mine) - dist(~mine)  # positive inside
    gy, gx = np.gradient(cv2.GaussianBlur(sd_photo, (0, 0), 3))
    uv, depth = cam.project(m.v)
    px = uv * size
    ok = ((px > 2) & (px < size - 3)).all(1)
    ix = np.clip(px.astype(int), 0, size - 1)
    rim = ok & (np.abs(sd_mine[ix[:, 1], ix[:, 0]]) < 2.0)
    if rim.sum() < 30:
        return m
    p = ix[rim]
    r = -sd_photo[p[:, 1], p[:, 0]] + 1.0  # pixels to travel towards the inside
    r[np.abs(r) > 0.06 * size] = 0  # larger gaps are missing objects, not a surface offset
    g = np.column_stack([gx[p[:, 1], p[:, 0]], gy[p[:, 1], p[:, 0]]])
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-6
    _, R = cam.basis()  # rows: right, up, backward
    step = (r[:, None] * g) / size * (np.abs(depth[rim]) / cam.focal)[:, None]
    move = step[:, :1] * R[0] - step[:, 1:] * R[1]
    pts = m.v[rim]
    pts, move = np.vstack([pts, pts * [1, -1, 1]]), np.vstack([move, move * [1, -1, 1]])
    d, j = cKDTree(pts).query(m.v, k=12)
    s = 0.045 * LENGTH
    w = np.exp(-0.5 * (d / s) ** 2)
    local = (move[j] * w[..., None]).sum(1) / (w.sum(1, keepdims=True) + 1e-9) * w.max(1, keepdims=True)
    return replace(m, v=m.v + 0.8 * local)


def realign_photo(m: Model, views: list[View], target: str) -> Model:
    """Re-estimate one camera against outline and part agreement, everything else fixed."""
    i = next(k for k, v in enumerate(views) if v.name == target)
    scene, cam, size = Scene(m.v, m.f), m.poses[i].camera, 160
    photo = resize_mask(views[i].alpha, size)
    lab = cv2.resize(views[i].label_map(), (size, size), interpolation=cv2.INTER_NEAREST)

    def at(x):
        return cam.with_(azimuth=cam.azimuth + x[0] * 3, elevation=cam.elevation + x[1] * 2, roll=cam.roll + x[2] * 1.5,
                         distance=cam.distance * (1 + x[3] * 0.03), cx=cam.cx + x[4] * 0.01, cy=cam.cy + x[5] * 0.01)

    def cost(x):
        r = scene.raster(at(x), size)
        both = r["mask"] & (lab >= 0)
        agree = (m.labels[r["face"][both]] == lab[both]).mean() if both.any() else 0
        return 1 - iou(r["mask"], photo) + 0.5 * (1 - agree)

    sim = np.vstack([np.zeros(6), np.eye(6) * 0.6])
    x = minimize(cost, np.zeros(6), method="Nelder-Mead", options={"initial_simplex": sim, "maxfev": 110}).x
    poses = list(m.poses)
    poses[i] = Pose(at(x), poses[i].iou, poses[i].reliable, poses[i].score)
    return replace(m, poses=poses)


def smooth_part(m: Model, views: list[View], target: str) -> Model:
    """Remove ripples from one part, leaving its border fixed."""
    k = PART_CLASSES.index(target)
    inside = np.zeros(len(m.v), bool)
    inside[m.f[m.labels == k]] = True
    inside[m.f[m.labels != k]] = False
    w = surface.taubin(m.v, m.f, 40)
    return replace(m, v=np.where(inside[:, None], w, m.v))


TOOLS = {
    "fit_outline": (fit_outline, "photo", "the body outline differs from the photo"),
    "realign_photo": (realign_photo, "photo", "the render is shifted or rotated relative to the photo"),
    "smooth_part": (smooth_part, "part", "a panel looks wavy or lumpy"),
}


# -- measurement ---------------------------------------------------------------------------------
def roughness(m: Model) -> float:
    n = surface.vertex_normals(m.v, m.f)
    return float(np.mean(1 - np.einsum("ij,ij->i", n, surface.laplacian_operator(len(m.v), m.f) @ n)))


def judges(m: Model, views: list[View], a: Action) -> tuple[Model, list[View]] | None:
    """The photos allowed to judge an action; None when nobody independent is left."""
    keep = [i for i, v in enumerate(views) if m.poses[i].reliable and not (a.tool == "fit_outline" and v.name == a.target)]
    return (replace(m, poses=[m.poses[i] for i in keep]), [views[i] for i in keep]) if keep else None


def measure(m: Model, views: list[View]) -> dict:
    s = silhouettes(Scene(m.v, m.f), views, m.poses, m.labels, SIZE)
    return {"iou": s["iou"], "parts": s.get("parts", 0.0), "roughness": roughness(m)}


def gain(a: dict, b: dict) -> float:
    """Outline first, then part agreement; smoothness only breaks ties."""
    return (b["iou"] - a["iou"]) + 0.4 * (b["parts"] - a["parts"]) + 0.05 * (a["roughness"] - b["roughness"])


# -- proposers -----------------------------------------------------------------------------------
def propose_from_metrics(m: Model, views: list[View], tried: set[Action]) -> list[Action]:
    scene, out = Scene(m.v, m.f), []
    for v, p in zip(views, m.poses):
        if p.reliable:
            miss = 1 - iou(scene.raster(p.camera, SIZE)["mask"], resize_mask(v.alpha, SIZE))
            out += [(miss, Action("fit_outline", v.name)), (0.8 * miss, Action("realign_photo", v.name))]
    done = {(a.tool, a.target) for a in tried}
    return [a for s, a in sorted(out, key=lambda t: -t[0]) if s > 0.01 and (a.tool, a.target) not in done]


class Reviewer:
    """Qwen3-VL 2B (4-bit, Apache-2.0) through MLX. Sees photo and render side by side."""

    REPO, REV = "mlx-community/Qwen3-VL-2B-Instruct-4bit", "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"

    def __init__(self) -> None:
        from huggingface_hub import snapshot_download
        from mlx_vlm import load
        path = snapshot_download(self.REPO, revision=self.REV)
        self.model, self.processor = load(path)
        self.config = self.model.config
        self.transcript: list[dict] = []

    def close(self) -> None:
        import gc

        import mlx.core as mx
        self.model = self.processor = None
        gc.collect()
        mx.clear_cache()

    def propose(self, m: Model, colors: np.ndarray, views: list[View], tried: set[Action]) -> list[Action]:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from PIL import Image
        scene, out = Scene(m.v, m.f), []
        for v, p in zip(views, m.poses):
            if not p.reliable:
                continue
            img, mask = shade(scene, p.camera, 384, colors, lit=True)
            photo = cv2.resize(np.where(v.mask[..., None], v.rgb, 1.0).astype(np.float32), (384, 384), interpolation=cv2.INTER_AREA)
            pair = np.hstack([photo, np.where(mask[..., None], img, 1.0)])
            parts = ", ".join(sorted({q.name for q in v.parts if q.name in PART_CLASSES}))
            text = ("Left: photo of a car. Right: our untextured 3D model from the same camera. Ignore colour and blur. "
                    "Find the single worst geometric difference and choose one tool.\n"
                    + "\n".join(f"- {k}: when {t[2]}" for k, t in TOOLS.items())
                    + f'\n- none: when the shapes already match\nParts: {parts}.\n'
                    'Answer with JSON only, no explanation: {"tool": "<tool>", "part": "<part>"}')
            prompt = apply_chat_template(self.processor, self.config, text, num_images=1)
            r = generate(self.model, self.processor, prompt, image=[Image.fromarray((np.clip(pair, 0, 1) * 255).astype(np.uint8))],
                         max_tokens=40, temperature=0.0, verbose=False)
            reply = getattr(r, "text", r)
            a = parse(reply, v.name)
            self.transcript.append({"photo": v.name, "reply": reply, "action": None if a is None else [a.tool, a.target]})
            if a and (a.tool, a.target) not in {(t.tool, t.target) for t in tried} | {(t.tool, t.target) for t in out}:
                out.append(a)
        return out


def parse(reply: str, photo: str) -> Action | None:
    """Model output is untrusted: accept only known tools and known parts."""
    hit = re.search(r"\{.*?\}", reply, re.S)
    try:
        d = json.loads(hit.group(0)) if hit else {}
    except json.JSONDecodeError:
        return None
    tool, part = d.get("tool"), str(d.get("part", "")).lower().strip()
    if not isinstance(tool, str) or tool not in TOOLS:
        return None
    if TOOLS[tool][1] == "photo":
        return Action(tool, photo, "vision model")
    return Action(tool, part, "vision model") if part in PART_CLASSES else None


# -- loop ----------------------------------------------------------------------------------------
def execute(m: Model, views: list[View], a: Action) -> Model:
    return TOOLS[a.tool][0](m, views, a.target)


def improve(m: Model, views: list[View], proposals, budget: int = 4, min_gain: float = 1e-3) -> tuple[Model, list[dict]]:
    """`proposals(model, tried)` -> actions. Runs until nothing helps or the budget is spent."""
    log, tried = [], set()
    while len(log) < budget:
        todo = proposals(m, tried)
        if not todo:
            break
        a = todo[0]
        tried.add(a)
        panel = judges(m, views, a)
        if panel is None:
            continue
        now = measure(*panel)
        new = execute(m, views, a)
        after = measure(*judges(new, views, a))
        g = gain(now, after)
        ok = g > min_gain
        log.append({"step": f"{a.tool.replace('_', ' ').capitalize()}: {a.target}", "accepted": bool(ok),
                    "before": {k: round(x, 4) for k, x in now.items()}, "after": {k: round(x, 4) for k, x in after.items()},
                    "detail": f"suggested by {a.source}" + (", judged on the other photos" if a.tool == "fit_outline" else "")})
        if ok:
            m = new
            tried = {t for t in tried if t == a}  # the picture changed, so others are worth another look
    return m, log
