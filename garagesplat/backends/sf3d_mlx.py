"""Stable Fast 3D through the community MLX port.

Weights are gated: the user accepts Stability AI's licence once and logs in to Hugging Face.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
from huggingface_hub import get_token, hf_hub_download, try_to_load_from_cache
from PIL import Image

from ..memory import release
from .base import Backend, RawMesh
from .external import checkout

REPO = "stabilityai/stable-fast-3d"
SETUP = "accept the licence at huggingface.co/stabilityai/stable-fast-3d, then run: uv run hf auth login"


class StableFast3D(Backend):
    name = "sf3d"
    label = "Stable Fast 3D (MLX)"
    license = "Stability AI Community License (free below US$1M annual revenue)"
    min_free_gb = 6.0  # free memory really used, measured; the process counter reads near 10 GB

    def __init__(self) -> None:
        self._model = self._decoder = None

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        try:
            import mlx.core  # noqa: F401
        except ImportError:
            return False, "install the MLX extra: uv sync --extra sf3d"
        if isinstance(try_to_load_from_cache(REPO, "model.safetensors"), str):
            return True, "ready"
        return (True, "downloads 4.0 GB on first use") if get_token() else (False, SETUP)

    def _load(self) -> None:
        if self._model is not None:
            return
        import mlx.core as mx
        mx.set_cache_limit(256 * 1024**2)
        weights = Path(hf_hub_download(REPO, "model.safetensors"))
        port = checkout("stable-fast-3d-mlx") / "mlx_port"
        # The port imports rembg for its own background removal, which we never use.
        if "rembg" not in sys.modules:
            stub = types.ModuleType("rembg")
            stub.new_session = lambda *a, **k: None
            sys.modules["rembg"] = stub
        if str(port) not in sys.path:
            sys.path.insert(0, str(port))
        from mlx_sf3d import MLXStableFast3D
        from phase5_query_decoder import MaterialMLP, load_into
        self._model = MLXStableFast3D(weights)
        self._decoder = MaterialMLP()
        load_into(self._decoder, mx.load(str(weights)))
        from mlx.utils import tree_map
        m = self._model
        for part in (m.camera_embedder, m.dino, m.tokenizer, m.backbone, m.post_processor):
            part.update(tree_map(lambda a: a.astype(mx.float16) if a.dtype == mx.float32 else a, part.parameters()))
            mx.eval(part.parameters())
        mx.clear_cache()

    def _encode(self, image: Image.Image):
        """The port's forward pass, evaluated stage by stage in half precision.

        As one lazy graph in full precision it peaked at 22.9 GB; this peaks near 9 GB and the
        result differs by 0.1 %.
        """
        import mlx.core as mx
        import mlx_sf3d as port
        m, half = self._model, mx.float16

        def done(x):
            mx.eval(x)
            mx.clear_cache()
            return x

        pose = mx.array(port._default_cond_c2w(port.DEFAULT_DISTANCE)).reshape(1, 1, 4, 4)
        lens = mx.array(port._intrinsic_normed(port.DEFAULT_FOVY_DEG, port.COND_IMAGE_SIZE)).reshape(1, 1, 3, 3)
        cam = m.camera_embedder(pose, lens).reshape(1, 768).astype(half)
        px = (mx.array(m.prepare_image(image, remove_bg=False))[None] - port.IMAGE_MEAN) / port.IMAGE_STD
        tokens = done(m.dino(px.astype(half), cam))
        planes = done(m.backbone(m.tokenizer(1), tokens))
        d = port._detokenize(planes, port.PLANE_SIZE, port.TRIPLANE_CHANNELS)
        b, n, ch, h, w = d.shape
        x = done(d.reshape(b * n, ch, h, w).transpose(0, 2, 3, 1))
        out = [done(m.post_processor(x[i : i + 1])) for i in range(n)]
        return done(mx.concatenate(out).transpose(0, 3, 1, 2).astype(mx.float32))

    def reconstruct(self, cutout: Image.Image, resolution: int = 256) -> RawMesh:
        self._load()
        import mlx.core as mx
        from phase5_query_decoder import query_triplane
        from phase7_isosurface import scene_codes_to_mesh
        codes = self._encode(cutout)
        v, f = scene_codes_to_mesh(codes, self._decoder)  # fixed 160^3 tetrahedral grid
        if not len(f):
            raise RuntimeError("Stable Fast 3D returned an empty mesh")
        cols = []
        for part in np.array_split(v.astype(np.float32), max(1, len(v) // 100_000)):
            out = self._decoder(query_triplane(mx.array(part), codes), ["features"])["features"]
            mx.eval(out)
            cols.append(np.array(out))
        f = f.astype(np.int64)
        t = v[f]
        if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:  # make winding outward
            f = f[:, ::-1]
        return RawMesh(v.astype(np.float64), f, np.concatenate(cols), 1.6, 40.0, {"backend": self.name, "resolution": 160})

    def unload(self) -> None:
        self._model = self._decoder = None
        release()
        if "mlx.core" in sys.modules:
            sys.modules["mlx.core"].clear_cache()
