"""Photo -> normalised, segmented view. Never edits the vehicle's design: only cropping,
background removal and a global (whole image) exposure gain are applied."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import vision

WORK = 1024  # square working resolution of every view
FOREGROUND = 0.85

VIEW_LABELS = ("front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right")

# car-part class -> coarse label used on the mesh
PART_CLASSES = ("paint", "glass", "wheel", "headlight", "taillight", "grille", "mirror", "bumper", "plate", "roof")
_TO_COARSE = {
    "wheel": "wheel", "headlight": "headlight", "tail_light": "taillight", "grille": "grille", "mirror": "mirror",
    "front_bumper": "bumper", "back_bumper": "bumper", "license_plate": "plate", "roof": "roof",
    "windshield": "glass", "back_windshield": "glass", "side_window": "glass",
}
# viewpoint evidence: class -> (weight, typical share of the vehicle's silhouette)
_FRONT = {"headlight": (1.0, 0.015), "grille": (0.8, 0.03), "front_bumper": (0.8, 0.15), "hood": (0.6, 0.12), "windshield": (0.3, 0.08)}
_REAR = {"tail_light": (1.0, 0.015), "back_bumper": (0.8, 0.15), "trunk": (0.6, 0.12), "back_windshield": (0.3, 0.08)}
_CONFLICTS = [("front_bumper", "back_bumper"), ("hood", "trunk"), ("windshield", "back_windshield"),
              ("headlight", "tail_light"), ("fender", "quarter_panel"), ("front_door", "back_door")]


@dataclass
class View:
    name: str
    rgb: np.ndarray  # (WORK,WORK,3) float sRGB, exposure normalised
    alpha: np.ndarray  # (WORK,WORK) float
    parts: list[vision.PartMask]  # masks in the square frame
    quality: dict
    facing: str  # one of VIEW_LABELS
    azimuth_hint: float | None  # vehicle-frame azimuth in degrees, 0 = front, 90 = vehicle's left side
    hint_confidence: float
    warnings: list[str] = field(default_factory=list)
    guided: bool = False  # viewpoint was given by the user, not inferred

    @property
    def mask(self) -> np.ndarray:
        return self.alpha > 0.5

    def cutout(self) -> Image.Image:
        return Image.fromarray((np.dstack([self.rgb, self.alpha]) * 255).round().astype(np.uint8), "RGBA")

    def label_map(self) -> np.ndarray:
        """(WORK,WORK) int8 index into PART_CLASSES, -1 where unlabelled/background."""
        out = np.full(self.alpha.shape, -1, np.int8)
        out[self.mask] = 0
        order = ["roof", "bumper", "glass", "grille", "headlight", "taillight", "wheel", "mirror", "plate"]
        coarse = sorted((p for p in self.parts if p.name in _TO_COARSE), key=lambda p: order.index(_TO_COARSE[p.name]))
        for p in coarse:
            out[p.mask & self.mask] = PART_CLASSES.index(_TO_COARSE[p.name])
        return out


def load_photo(path) -> Image.Image:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((2048, 2048), Image.LANCZOS)
    return im


def assess_quality(im: Image.Image, det: vision.Detection | None, alpha: np.ndarray) -> tuple[dict, list[str]]:
    """Scores in [0,1] plus plain-language advice."""
    a, warn = alpha > 0.5, []
    if det is None or a.sum() < 500:
        return {"score": 0.0, "sharpness": 0.0, "exposure": 0.0, "coverage": 0.0, "complete": 0.0}, ["No vehicle found in this photo."]
    H, W = a.shape
    ys, xs = np.nonzero(a)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = cv2.cvtColor(np.asarray(im)[y0 : y1 + 1, x0 : x1 + 1], cv2.COLOR_RGB2GRAY)
    s = 640 / max(crop.shape)
    g = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    lap = cv2.Laplacian(g, cv2.CV_64F)[cv2.resize(a[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8), g.shape[::-1]) > 0]
    sharp = float(np.clip(np.sqrt(lap.var()) / 28, 0, 1))
    lum = np.asarray(im.convert("L"))[a]
    clipped = float((lum > 250).mean() + (lum < 5).mean())
    expo = float(np.clip(1 - 2.0 * clipped, 0, 1) * np.clip(np.median(lum) / 45, 0, 1))
    size = max(x1 - x0, y1 - y0)
    cover = float(np.clip(size / 900, 0, 1))
    b = 3
    touch = max(a[:, :b].any(1).mean(), a[:, -b:].any(1).mean(), a[:b].any(0).mean(), a[-b:].any(0).mean())
    complete = float(np.clip(1 - 4 * touch, 0, 1))
    if sharp < 0.35: warn.append("Looks blurry. Hold steady or move closer.")
    if expo < 0.5: warn.append("Exposure is off (very dark or blown out).")
    if cover < 0.6: warn.append("The vehicle is small in frame. Move closer.")
    if complete < 0.8: warn.append("Part of the vehicle is cut off at the edge.")
    score = 0.3 * sharp + 0.2 * expo + 0.2 * cover + 0.3 * complete
    return {k: round(v, 3) for k, v in dict(score=score, sharpness=sharp, exposure=expo, coverage=cover, complete=complete).items()}, warn


def resolve_conflicts(parts: list[vision.PartMask]) -> list[vision.PartMask]:
    """The detector may return the same region as e.g. hood *and* trunk: keep the better one."""
    keep = []
    for p in sorted(parts, key=lambda p: -p.score):
        clash = False
        for q in keep:
            if p.name == q.name or (p.name, q.name) in _CONFLICTS or (q.name, p.name) in _CONFLICTS:
                inter = (p.mask & q.mask).sum()
                clash |= inter > 0.5 * max(1, min(p.mask.sum(), q.mask.sum()))
            else:  # any two labels on practically the same pixels cannot both be right
                clash |= (p.mask & q.mask).sum() > 0.6 * max(1, (p.mask | q.mask).sum())
        if not clash and p.mask.any():
            keep.append(p)
    return keep


def classify_view(parts: list[vision.PartMask], mask: np.ndarray) -> tuple[str, float | None, float]:
    """Viewpoint from which parts are visible and where: returns (label, azimuth hint, confidence)."""
    total = max(1, mask.sum())
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return "front", None, 0.0
    w = np.ptp(xs) + 1

    def evidence(table):
        return [(table[p.name][0] * p.score * min(1, p.mask.sum() / total / table[p.name][1]), np.nonzero(p.mask)[1].mean())
                for p in parts if p.name in table and p.mask.any()]

    f, r = evidence(_FRONT), evidence(_REAR)
    fs, rs = sum(e[0] for e in f), sum(e[0] for e in r)
    aspect = w / (np.ptp(ys) + 1)
    # 0 = pure end view (about 1.3:1), 1 = pure side view (about 3.3:1)
    side = float(np.clip((aspect - 1.35) / 1.9, 0, 1))
    is_front = fs >= rs
    conf = abs(fs - rs) / max(fs + rs, 1e-6) if fs + rs > 0.2 else 0.0
    # Which way does the nose point in the image?  +1 = nose towards the right edge.
    fx = sum(e[0] * e[1] for e in f) / fs if fs > 0 else None
    rx = sum(e[0] * e[1] for e in r) / rs if rs > 0 else None
    mid = (xs.min() + xs.max()) / 2
    if min(fs, rs) > 0.25 * max(fs, rs) and side > 0.6:
        nose = np.sign(fx - rx)
        ang = 90.0
        conf = min(1.0, abs(fx - rx) / w / 0.5)  # both ends visible, far apart: certainly a side view
    else:
        end = fx if is_front else rx
        off = 0.0 if end is None else (end - mid) / w
        nose = (np.sign(off) or 1.0) * (1 if is_front else -1)
        ang = 15 + 55 * side if abs(off) > 0.07 else 8 * side
    if not is_front and ang != 90.0:
        ang = 180 - ang
    # Seen from the vehicle's right side, the nose points to the image's right.
    az = -nose * ang
    label = VIEW_LABELS[int(np.round((az % 360) / 45)) % 8]
    return label, float(az % 360), float(conf)


def _square(arr: np.ndarray, box, interp) -> np.ndarray:
    cx, cy, size = box
    M = np.array([[WORK / size, 0, WORK / 2 - cx * WORK / size], [0, WORK / size, WORK / 2 - cy * WORK / size]])
    if WORK / size < 0.6 and interp != cv2.INTER_NEAREST:  # avoid aliasing on strong minification
        arr = cv2.GaussianBlur(arr, (0, 0), 0.4 * size / WORK)
    return cv2.warpAffine(arr, M, (WORK, WORK), flags=interp)


def _bleed(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace background colour by the nearest vehicle colour so edges carry no halo."""
    from scipy.ndimage import distance_transform_edt
    solid = alpha > 0.9
    if not solid.any():
        return rgb
    idx = distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return np.where(solid[..., None], rgb, rgb[idx[0], idx[1]])


def exposure_gain(rgb: np.ndarray, mask: np.ndarray, target: float | None) -> float:
    lin = np.median((rgb[mask] ** 2.2).mean(1)) if mask.any() else 0.2
    return 1.0 if target is None else float(np.clip((target / max(lin, 1e-3)) ** (1 / 2.2), 0.75, 1.35))


def prepare(photos: list[tuple[str, Image.Image]], progress=lambda *_: None, slots: list[str | None] | None = None) -> list[View]:
    """`slots` optionally names the viewpoint of each photo (guided capture)."""
    slots = slots or [None] * len(photos)
    ims = [im for _, im in photos]
    progress("Finding the vehicle", 0.0)
    dets = vision.detect_vehicles(ims)
    progress("Removing the background", 0.35)
    alphas = vision.matte(ims, dets)
    frames = []
    for im, det, al in zip(ims, dets, alphas):
        q, warn = assess_quality(im, det, al)
        m = al > 0.5
        if m.sum() < 500:
            frames.append((None, None, q, warn))
            continue
        ys, xs = np.nonzero(m)
        box = ((xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2, max(np.ptp(xs), np.ptp(ys)) / FOREGROUND)
        rgb = _bleed(np.asarray(im, np.float32) / 255, al)
        frames.append((np.clip(_square(rgb, box, cv2.INTER_CUBIC), 0, 1), np.clip(_square(al, box, cv2.INTER_LINEAR), 0, 1), q, warn))
    good = [f for f in frames if f[0] is not None]
    progress("Reading body panels", 0.75)
    grey = [Image.fromarray(((f[0] * f[1][..., None] + 0.5 * (1 - f[1][..., None])) * 255).astype(np.uint8)) for f in good]
    parts = iter(vision.segment_parts(grey))
    target = float(np.median([np.median((f[0][f[1] > 0.5] ** 2.2).mean(1)) for f in good])) if len(good) > 1 else None
    views = []
    for (name, _), slot, (rgb, al, q, warn) in zip(photos, slots, frames):
        if rgb is None:
            views.append(View(name, np.zeros((WORK, WORK, 3), np.float32), np.zeros((WORK, WORK), np.float32), [], q, "front", None, 0.0, warn))
            continue
        ps = next(parts)
        for p in ps:
            p.mask = p.mask & (al > 0.5)
        ps = resolve_conflicts(ps)
        label, az, conf = classify_view(ps, al > 0.5)
        if slot in VIEW_LABELS:
            guess = az
            label, az = slot, 45.0 * VIEW_LABELS.index(slot)
            tolerance = 20 if "-" in slot else 8
            if conf > 0.5 and abs((guess - az + 180) % 360 - 180) < tolerance:
                az = guess  # detector agrees with the user and is more precise
            conf = 1.0
        rgb = np.clip(rgb * exposure_gain(rgb, al > 0.5, target), 0, 1).astype(np.float32)
        views.append(View(name, rgb, al.astype(np.float32), ps, q, label, az, conf, warn, slot in VIEW_LABELS))
    return views


def choose_primary(views: list[View]) -> int:
    """Single-image priors work best on sharp, complete three-quarter views."""
    bonus = {"front-left": 0.35, "front-right": 0.35, "rear-left": 0.22, "rear-right": 0.22, "left": 0.1, "right": 0.1}
    return int(np.argmax([v.quality["score"] + bonus.get(v.facing, 0.0) if v.quality["score"] > 0 else -1 for v in views]))
