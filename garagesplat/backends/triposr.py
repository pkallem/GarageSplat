from __future__ import annotations

import numpy as np
import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from PIL import Image

from ..memory import release
from .base import Backend, RawMesh

REPO = "stabilityai/TripoSR"


def _smooth_density(level: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(level, 0.7)


class TripoSR(Backend):
    name = "triposr"
    label = "TripoSR (PyTorch / Metal)"
    license = "MIT (code and weights)"
    min_free_gb = 3.0

    def __init__(self) -> None:
        self._model = None

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        cached = isinstance(try_to_load_from_cache(REPO, "model.ckpt"), str)
        return True, "ready" if cached else "downloads 1.7 GB on first use"

    def _load(self):
        if self._model is None:
            from pathlib import Path

            from ..vendor.tsr.system import TSR
            hf_hub_download(REPO, "config.yaml")
            folder = Path(hf_hub_download(REPO, "model.ckpt")).parent
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            self._model = TSR.from_pretrained(str(folder), "config.yaml", "model.ckpt").to(self.device).eval()
        return self._model

    @torch.inference_mode()
    def reconstruct(self, cutout: Image.Image, resolution: int = 256) -> RawMesh:
        from skimage.measure import marching_cubes
        model = self._load()
        rgba = np.asarray(cutout.convert("RGBA"), np.float32) / 255
        rgb = rgba[..., :3] * rgba[..., 3:] + 0.5 * (1 - rgba[..., 3:])
        code = model([rgb], device=self.device)[0]
        radius = model.renderer.cfg.radius
        model.renderer.set_chunk_size(0)

        # Evaluate density slab by slab so peak memory does not grow with resolution^3.
        axis = torch.linspace(-radius, radius, resolution, device=self.device)
        yz = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).view(-1, 2)
        volume = np.empty((resolution,) * 3, np.float32)
        slab = 4
        for i in range(0, resolution, slab):
            xs = axis[i : i + slab]
            pts = torch.cat([xs.repeat_interleave(len(yz))[:, None], yz.repeat(len(xs), 1)], 1)
            d = model.renderer.query_triplane(model.decoder, pts, code)["density_act"]
            volume[i : i + slab] = d.view(len(xs), resolution, resolution).float().cpu().numpy()
        # Density is exponential in the network output: extract in log space for smooth surfaces.
        level = _smooth_density(np.log(np.clip(volume, 1e-4, None)) - np.log(25.0))
        v, f, _, _ = marching_cubes(level, 0.0, gradient_direction="ascent")
        v = v / (resolution - 1) * 2 * radius - radius

        colors = []
        for part in np.array_split(v.astype(np.float32), max(1, len(v) // 200_000)):
            q = model.renderer.query_triplane(model.decoder, torch.from_numpy(part).to(self.device), code)
            colors.append(q["color"].float().cpu().numpy())
        del code
        return RawMesh(v.astype(np.float64), f.astype(np.int64), np.concatenate(colors), 1.9, 40.0,
                       {"backend": self.name, "resolution": resolution})

    def unload(self) -> None:
        self._model = None
        release()
