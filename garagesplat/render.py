"""Small headless renderer: Embree ray casting + numpy shading.

Used for silhouettes, depth, visibility, analysis-by-synthesis and thumbnails. It needs no
OpenGL context, so it behaves identically in the server, in tests and over ssh.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import trimesh


@dataclass(frozen=True)
class Camera:
    """Orbit camera, Z up. azimuth 0 looks from +X, 90 from +Y."""

    azimuth: float = 0.0
    elevation: float = 0.0
    roll: float = 0.0
    distance: float = 1.9
    fovy: float = 40.0
    # principal point shift, in units of image size (absorbs crop offsets)
    cx: float = 0.0
    cy: float = 0.0
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def with_(self, **kw) -> "Camera":
        return replace(self, **kw)

    @property
    def focal(self) -> float:  # in units of image size
        return 0.5 / np.tan(np.radians(self.fovy) / 2)

    def basis(self) -> tuple[np.ndarray, np.ndarray]:
        """(position, R) with R rows = right, up, backward."""
        a, e, r = np.radians([self.azimuth, self.elevation, self.roll])
        back = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([-np.sin(a), np.cos(a), 0.0])
        up = np.cross(back, right)
        right, up = np.cos(r) * right + np.sin(r) * up, -np.sin(r) * right + np.cos(r) * up
        return back * self.distance + np.asarray(self.target), np.stack([right, up, back])

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points -> (uv in [0,1] image coordinates with v down, depth)."""
        pos, R = self.basis()
        c = (pts - pos) @ R.T
        z = np.maximum(-c[:, 2], 1e-6)
        uv = np.stack([0.5 + self.cx + self.focal * c[:, 0] / z, 0.5 + self.cy - self.focal * c[:, 1] / z], 1)
        return uv, z

    def rays(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        pos, R = self.basis()
        g = (np.arange(size) + 0.5) / size
        u, v = np.meshgrid(g, g)
        d = np.stack([(u - 0.5 - self.cx) / self.focal, -(v - 0.5 - self.cy) / self.focal, -np.ones_like(u)], -1)
        d = d.reshape(-1, 3) @ R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.broadcast_to(pos, d.shape), d


class Scene:
    """A mesh prepared for repeated ray queries."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        self.v, self.f = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
        self._scene = rtcore_scene.EmbreeScene()
        TriangleMesh(self._scene, self.v[self.f].astype(np.float32))

    def cast(self, origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """First hit: (face index or -1, distance or inf)."""
        o, d = origins.astype(np.float32), dirs.astype(np.float32)
        out = self._scene.run(o, d, query="INTERSECT", output=1)
        face, t = out["primID"].astype(np.int64), out["tfar"].astype(np.float64)
        return face, np.where(face >= 0, t, np.inf)

    def raster(self, cam: Camera, size: int) -> dict[str, np.ndarray]:
        o, d = cam.rays(size)
        face, t = self.cast(o, d)
        hit = face >= 0
        pos = np.zeros_like(d)
        pos[hit] = o[hit] + d[hit] * t[hit, None]
        return {"face": face.reshape(size, size), "mask": hit.reshape(size, size), "dir": d.reshape(size, size, 3),
                "pos": pos.reshape(size, size, 3), "t": t.reshape(size, size)}

    def bary(self, face: np.ndarray, pos: np.ndarray) -> np.ndarray:
        b = trimesh.triangles.points_to_barycentric(self.v[self.f[face]], pos, method="cross")
        b = np.clip(np.nan_to_num(b, nan=1 / 3), 0, 1)
        return b / b.sum(1, keepdims=True)


def shade(scene: Scene, cam: Camera, size: int, vertex_colors: np.ndarray | None = None, uv: np.ndarray | None = None,
          texture: np.ndarray | None = None, lit: bool = False, background: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb float image, mask)."""
    r = scene.raster(cam, size)
    m = r["mask"]
    img = np.full((size, size, 3), background, np.float32)
    if m.any():
        face, pos = r["face"][m], r["pos"][m]
        b = scene.bary(face, pos)
        if texture is not None:
            p = np.einsum("ij,ijk->ik", b, uv[scene.f[face]])
            h, w = texture.shape[:2]
            x = np.clip((p[:, 0] * w).astype(int), 0, w - 1)
            y = np.clip(((1 - p[:, 1]) * h).astype(int), 0, h - 1)
            col = texture[y, x].astype(np.float32)
            if texture.dtype == np.uint8:
                col = col / 255
        elif vertex_colors is not None:
            col = np.einsum("ij,ijk->ik", b, vertex_colors[scene.f[face]])
        else:
            col = np.full((m.sum(), 3), 0.75)
        if lit:
            tri = scene.v[scene.f[face]]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            col = col * (0.45 + 0.55 * np.abs((n * r["dir"][m]).sum(1)))[:, None]
        img[m] = col
    return img, m
