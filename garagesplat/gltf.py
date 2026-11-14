"""Minimal GLB 2.0 writer with KHR_materials_clearcoat, plus OBJ/MTL export."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .materials import MATERIALS


def to_yup(p: np.ndarray) -> np.ndarray:
    """Vehicle frame (nose +X, left +Y, up +Z) -> glTF (nose +Z, left +X, up +Y)."""
    return p[..., [1, 2, 0]]


def _png(img: np.ndarray, jpeg: int = 0) -> tuple[bytes, str]:
    im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)) if img.dtype != np.uint8 else Image.fromarray(img)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=jpeg, subsampling=0) if jpeg else im.save(b, "PNG")
    return b.getvalue(), "image/jpeg" if jpeg else "image/png"


class Writer:
    def __init__(self, extras: dict | None = None):
        self.j = {"asset": {"version": "2.0", "generator": "GarageSplat"}, "scene": 0, "scenes": [{"nodes": []}],
                  "nodes": [], "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": [],
                  "textures": [], "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]}
        if extras:
            self.j["asset"]["extras"] = extras
        self.bin = bytearray()

    def _view(self, data: bytes, target: int | None = None) -> int:
        self.bin += b"\0" * (-len(self.bin) % 4)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.bin += data
        self.j["bufferViews"].append(v)
        return len(self.j["bufferViews"]) - 1

    def accessor(self, a: np.ndarray, kind: str, index: bool = False) -> int:
        a = np.ascontiguousarray(a, np.uint32 if index else np.float32)
        d = {"bufferView": self._view(a.tobytes(), 34963 if index else 34962), "componentType": 5125 if index else 5126,
             "count": len(a), "type": kind}
        if kind == "VEC3":
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        self.j["accessors"].append(d)
        return len(self.j["accessors"]) - 1

    def texture(self, img: np.ndarray, jpeg: int = 0) -> int:
        data, mime = _png(img, jpeg)
        self.j["images"].append({"bufferView": self._view(data), "mimeType": mime})
        self.j["textures"].append({"sampler": 0, "source": len(self.j["images"]) - 1})
        return len(self.j["textures"]) - 1

    def material(self, name: str, texture: int | None = None, color=(1, 1, 1), double: bool = False, preset: str | None = None) -> int:
        p = MATERIALS[preset or name]
        m = {"name": name, "doubleSided": double, "pbrMetallicRoughness": {
            "baseColorFactor": [*map(float, color), 1.0], "metallicFactor": p["metallic"], "roughnessFactor": p["roughness"]}}
        if texture is not None:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture}
        if p["clearcoat"]:
            m["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": p["clearcoat"], "clearcoatRoughnessFactor": p["clearcoat_roughness"]}}
            self.j["extensionsUsed"] = ["KHR_materials_clearcoat"]
        self.j["materials"].append(m)
        return len(self.j["materials"]) - 1

    def mesh(self, name: str, v, n, uv, prims: list[tuple[np.ndarray, int]], color=None) -> int:
        attrs = {"POSITION": self.accessor(v, "VEC3"), "NORMAL": self.accessor(n, "VEC3")}
        if uv is not None:
            attrs["TEXCOORD_0"] = self.accessor(np.column_stack([uv[:, 0], 1 - uv[:, 1]]), "VEC2")
        if color is not None:
            attrs["COLOR_0"] = self.accessor(color, "VEC3")
        ps = [{"attributes": attrs, "indices": self.accessor(f.reshape(-1), "SCALAR", True), "material": m} for f, m in prims if len(f)]
        self.j["meshes"].append({"name": name, "primitives": ps})
        return len(self.j["meshes"]) - 1

    def node(self, name: str, mesh: int, translation=None, rotation=None) -> None:
        d = {"name": name, "mesh": mesh}
        if translation is not None:
            d["translation"] = [float(x) for x in translation]
        if rotation is not None:
            d["rotation"] = [float(x) for x in rotation]
        self.j["nodes"].append(d)
        self.j["scenes"][0]["nodes"].append(len(self.j["nodes"]) - 1)

    def save(self, path: Path) -> None:
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.j["buffers"] = [{"byteLength": len(self.bin)}]
        js = json.dumps({k: v for k, v in self.j.items() if v != []}, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.bin))
        out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin)
        Path(path).write_bytes(out)
