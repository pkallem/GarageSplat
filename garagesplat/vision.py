"""Pretrained perception: vehicle detection, matting and car-part segmentation.

Each model is loaded, used for all photos and then released, so they never coexist in memory.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from .memory import release

BIREFNET, BIREFNET_REV = "ZhengPeng7/BiRefNet", "ee8863f3d5a45cee9a24359528309b5b8b8ced06"
PARTS_REPO, PARTS_REV = "azizziy/car-parts-rfdetr-seg-small", "c58aa071c5f37a9545abbfa236e0ea289e4397c7"
VEHICLES = {3: "car", 6: "bus", 8: "truck", 4: "motorcycle"}  # COCO ids


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    score: float
    label: str
    others: int  # further vehicles in frame
    mask: np.ndarray  # bool (H,W), coarse instance mask
    foreign: np.ndarray  # bool (H,W), pixels claimed by other vehicles or by people


def detect_vehicles(images: list[Image.Image]) -> list[Detection | None]:
    """Most prominent vehicle per photo: score x area x centrality."""
    from rfdetr import RFDETRSegSmall
    model = RFDETRSegSmall(device=device())
    out: list[Detection | None] = []
    for im in images:
        W, H = im.size
        f = model.predict(im.convert("RGB"), threshold=0.3)
        found = [(tuple(map(float, b)), float(s), int(c), np.asarray(m, bool))
                 for b, s, c, m in zip(f.xyxy, f.confidence, f.class_id, f.mask)]
        best, rank = None, 0.0
        for k, (b, score, c, m) in enumerate(found):
            if c not in VEHICLES:
                continue
            off = abs((b[0] + b[2]) / 2 / W - 0.5) + abs((b[1] + b[3]) / 2 / H - 0.5)
            r = score * (b[2] - b[0]) * (b[3] - b[1]) / (W * H) * (1.2 - off)
            if r > rank:
                best, rank = k, r
        if best is None:
            out.append(None)
            continue
        box, score, c, mask = found[best]
        foreign, n = np.zeros((H, W), bool), 0
        for k, (b, s, cc, m) in enumerate(found):
            if k == best or cc not in {1, *VEHICLES} or not m.any():
                continue
            if (m & mask).sum() > 0.5 * m.sum():  # duplicate detection, or someone inside the car
                continue
            n += cc in VEHICLES
            foreign |= m & ~mask
        out.append(Detection(box, score, VEHICLES[c], n, mask, foreign))
    del model
    release()
    return out


@torch.inference_mode()
def matte(images: list[Image.Image], detections: list[Detection | None]) -> list[np.ndarray]:
    """Soft alpha (H,W) in [0,1] of the detected vehicle, computed on its crop so that
    neighbouring cars do not steal the saliency."""
    from transformers import AutoModelForImageSegmentation
    model = AutoModelForImageSegmentation.from_pretrained(BIREFNET, revision=BIREFNET_REV, trust_remote_code=True)
    dev = device()
    half = torch.float16 if dev == "mps" else torch.float32  # fp16: half the memory, same mask
    model = model.to(dev, half).eval()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    out = []
    for im, det in zip(images, detections):
        W, H = im.size
        x0, y0, x1, y1 = det.box if det else (0, 0, W, H)
        pad = 0.06 * max(x1 - x0, y1 - y0) if det else 0
        c = [int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad)), int(min(H, y1 + pad))]
        crop = im.convert("RGB").crop(c)
        x = (np.asarray(crop.resize((1024, 1024), Image.BILINEAR), np.float32) / 255 - mean) / std
        t = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(dev, half)
        a = model(t)[-1].sigmoid()[0, 0].float().cpu().numpy()
        a = cv2.resize(a, crop.size, interpolation=cv2.INTER_LINEAR)
        full = np.zeros((H, W), np.float32)
        full[c[1] : c[3], c[0] : c[2]] = a
        if det:
            full[det.foreign] = 0
        out.append(_largest_component(full))
    del model
    release()
    return out


def _largest_component(alpha: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8), connectivity=8)
    if n <= 1:
        return alpha
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    near = cv2.dilate((lab == keep).astype(np.uint8), np.ones((5, 5), np.uint8))
    return alpha * near


@dataclass
class PartMask:
    name: str
    score: float
    mask: np.ndarray  # bool (H,W)


def segment_parts(images: list[Image.Image], threshold: float = 0.35) -> list[list[PartMask]]:
    from rfdetr import RFDETR
    path = hf_hub_download(PARTS_REPO, "car-parts-rfdetr-seg-small.pth", revision=PARTS_REV)
    model = RFDETR.from_checkpoint(path, device=device())
    names = model.class_names
    out = []
    for im in images:
        f = model.predict(im.convert("RGB"), threshold=threshold)
        out.append([PartMask(names[int(c)], float(s), np.asarray(m, bool)) for c, s, m in zip(f.class_id, f.confidence, f.mask)])
    del model
    release()
    return out
