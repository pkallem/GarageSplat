"""TRELLIS.2 through trellis2mlx, run as a subprocess (slow, highest geometric detail).

Requires manual approval for Meta's gated DINOv3 weights and about 17 GB of downloads.
EXPERIMENTAL: this adapter follows the port's documented CLI but has not been run end to end here.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from .base import Backend, RawMesh
from .external import ROOT, checkout


class Trellis2(Backend):
    name = "trellis2"
    label = "TRELLIS.2 (MLX, slow, experimental)"
    license = "MIT weights and port; DINOv3 licence for the image encoder"
    min_free_gb = 12.0

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        need = [("facebook/dinov3-vitl16-pretrain-lvd1689m", "model.safetensors"),
                ("microsoft/TRELLIS.2-4B", "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors")]
        missing = [r for r, f in need if not isinstance(try_to_load_from_cache(r, f), str)]
        if missing:
            return False, "needs weights: " + ", ".join(missing) + " (see README)"
        return (True, "ready") if (ROOT / "trellis2mlx/.venv").exists() else (False, "run scripts/setup_trellis2.sh")

    def reconstruct(self, cutout: Image.Image, resolution: int = 512) -> RawMesh:
        import trimesh
        repo = checkout("trellis2mlx")
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.png", Path(tmp) / "out.glb"
            cutout.save(src)
            subprocess.run([str(repo / ".venv/bin/python"), "generate.py", "--image", str(src), "--output", str(out), "--seed", "42",
                            "--steps", "8", "--no-cascade", "--target-faces", "100000", "--texture-size", "1024", "--simplify-first",
                            "--no-hole-fill", "--repair-exterior-surface", "--save-checkpoints", str(Path(tmp) / "ck")],
                           cwd=repo, env={**os.environ, "PYTHONPATH": "."}, check=True)
            m = trimesh.load(out, force="mesh")
        col = np.asarray(m.visual.to_color().vertex_colors[:, :3], np.float32) / 255
        v = np.asarray(m.vertices)[:, [2, 0, 1]]  # glTF Y-up, front +Z -> camera on +X, Z up
        return RawMesh(v, np.asarray(m.faces, np.int64), col, 2.0, 40.0, {"backend": self.name})
