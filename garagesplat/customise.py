"""Non-destructive looks. The reconstruction on disk is never modified: a look is applied to a
copy at export time, and the web viewer applies the same operations live."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import materials, wheels
from .gltf import Writer, to_yup

WHEEL_STYLES = ("original", "five-spoke", "mesh", "turbine", "disc")
FINISHES = {"gloss": (0.15, 0.38, 1.0), "metallic": (0.55, 0.34, 1.0), "satin": (0.3, 0.55, 0.15), "matte": (0.05, 0.85, 0.0)}


@dataclass
class Look:
    paint: str | None = None  # "#rrggbb"
    finish: str = "gloss"
    wheels: str = "original"
    tint: float = 0.0  # 0..1
    chrome_delete: bool = False
    ride_height: float = 0.0  # metres, negative = lower

    def validate(self) -> "Look":
        if self.paint is not None and not (len(self.paint) == 7 and self.paint[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in self.paint[1:])):
            raise ValueError("paint must look like #1a2b3c")
        if self.finish not in FINISHES or self.wheels not in WHEEL_STYLES:
            raise ValueError("unknown finish or wheel style")
        self.tint = float(np.clip(self.tint, 0, 1))
        self.ride_height = float(np.clip(self.ride_height, -0.08, 0.08))
        return self


def wheel_face(style: str, size: int = 512) -> np.ndarray:
    """Procedural alloy designs sharing the photo rims' layout (tyre outside `RIM` radius)."""
    g = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(g, -g)
    r, a = np.hypot(x, y), np.arctan2(y, x)
    ss = lambda d: np.clip(0.5 + d * size / 3, 0, 1)
    rim = 0.78
    if style == "five-spoke":
        k = np.abs((a * 5 / (2 * np.pi) + 0.25) % 1 - 0.5) * 2 * np.pi / 5
        metal = ss(0.085 + 0.05 * r - np.sin(np.minimum(k, 1.5)) * r)
    elif style == "mesh":
        lines = [np.abs(((a + s * r * 1.1) * 10 / (2 * np.pi)) % 1 - 0.5) * 2 * np.pi / 10 * r for s in (1, -1)]
        metal = np.maximum(ss(0.024 - lines[0]), ss(0.024 - lines[1]))
    elif style == "turbine":
        k = ((a + 0.9 * r) * 12 / (2 * np.pi)) % 1
        metal = ss((0.55 - np.abs(k - 0.5) * 2) * 0.12 * r + 0.004)
    else:  # disc: smooth aero cover with slots
        k = np.abs(((a) * 8 / (2 * np.pi)) % 1 - 0.5) * 2 * np.pi / 8 * r
        metal = 1 - ss(0.018 - k) * ss(0.12 - np.abs(r - 0.52))
    metal = np.maximum(metal * (r < rim), np.maximum(ss(0.15 - r), ss(0.03 - np.abs(r - rim + 0.03))))
    shade = 0.62 + 0.16 * y + 0.08 * np.cos(3 * a)
    img = 0.03 + (shade - 0.03) * metal
    img = np.where(r > rim, 0.045, img)
    bolts = sum(ss(0.016 - np.hypot(x - 0.085 * np.cos(t), y - 0.085 * np.sin(t))) for t in np.arange(5) * 2 * np.pi / 5)
    img = img * (1 - 0.7 * np.clip(bolts, 0, 1))
    return np.repeat(np.clip(img, 0, 1)[..., None], 3, 2).astype(np.float32)


def _hex(c: str) -> np.ndarray:
    return np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def styled_albedo(folder: Path, look: Look) -> np.ndarray:
    col = np.asarray(Image.open(folder / "albedo.png"), np.float32) / 255
    if look.paint is None and not look.tint and not look.chrome_delete:
        return col
    mask = np.asarray(Image.open(folder / "masks.png"), np.float32) / 255
    base = np.array(json.loads((folder / "model.json").read_text())["paint"], np.float32)
    if look.paint:
        col = materials.recolour(col, mask[..., 0], base, _hex(look.paint))
    if look.tint:
        g = cv2.GaussianBlur(mask[..., 1], (0, 0), 1.0)[..., None] * look.tint
        col = col * (1 - g) + (col * 0.12 + 0.012) * g
    if look.chrome_delete:
        c = mask[..., 2:3]
        col = col * (1 - c) + (0.03 + 0.10 * materials.lum(col)[..., None]) * c
    return np.clip(col, 0, 1).astype(np.float32)


def export_glb(folder: Path, path: Path, look: Look) -> Path:
    folder = Path(folder)
    d = np.load(folder / "model.npz")
    meta = json.loads((folder / "model.json").read_text())
    k, ws = meta["metres"], meta["wheels"]
    w = Writer({"units": "metres (nominal)", "note": "Scale assumes a 4.5 m vehicle"})
    tex = w.texture(styled_albedo(folder, look), jpeg=94)
    names, prims = materials.MATERIAL_NAMES, []
    for i, name in enumerate(names):
        sel = d["f"][d["mat"] == i]
        if not len(sel):
            continue
        preset = "Trim" if name == "Chrome" and look.chrome_delete else name
        m = w.material(name, tex, preset=preset, double=name == "Paint")
        if name == "Paint":
            met, rough, cc = FINISHES[look.finish]
            mat = w.j["materials"][m]
            mat["pbrMetallicRoughness"].update(metallicFactor=met, roughnessFactor=rough)
            mat["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"] = cc
        prims.append((sel, m))
    lift = np.array([0, look.ride_height if ws else 0.0, 0])
    w.node("Body", w.mesh("Body", to_yup(d["v"]) * k, to_yup(d["n"]), d["uv"], prims), translation=lift)
    if ws:
        s = wheels.WheelSet(**{x: ws[x] for x in ("x_front", "x_rear", "radius", "y_outer", "ground")})
        wv, wf = wheels.wells(s, 0.5)
        from .surface import vertex_normals
        dark = w.material("Underbody", None, (0.012, 0.012, 0.013), double=True)
        w.node("WheelWells", w.mesh("WheelWells", to_yup(wv) * k, to_yup(vertex_normals(wv, wf)), None, [(wf, dark)]), translation=lift)
        for axle in ("front", "rear"):
            if look.wheels == "original":
                face, ratio = np.asarray(Image.open(folder / f"wheel_{axle}.png"), np.float32) / 255, float(d[f"ratio_{axle}"])
            else:
                face, ratio = wheel_face(look.wheels), 0.8
            t = w.texture(face, jpeg=94)
            m = wheels.wheel_mesh(s, ratio)
            mats = [w.material("Rubber", t), w.material("Alloy", t)]
            for x, nm in zip(mats, ("Rubber", "Alloy")):
                w.j["materials"][x]["name"] = f"{nm}_{axle}"
            mesh = w.mesh(f"Wheel_{axle}", to_yup(m["v"]) * k, to_yup(m["n"]), m["uv"], [(m["f"][m["kind"] == j], mats[j]) for j in (0, 1)])
            for side in ("left", "right"):
                c = to_yup(s.centres()[f"{axle}_{side}"]) * k
                w.node(f"Wheel_{axle}_{side}", mesh, c, None if side == "left" else (0, 1, 0, 0))
    w.save(path)
    return path


def export_obj(folder: Path, path: Path, look: Look) -> Path:
    """Zip with OBJ + MTL + textures, converted from the same GLB so both formats always match."""
    import tempfile
    import zipfile

    import trimesh
    with tempfile.TemporaryDirectory() as tmp:
        glb = export_glb(folder, Path(tmp) / "m.glb", look)
        scene = trimesh.load(glb)
        lines, mtl, n, seen = ["mtllib vehicle.mtl"], [], 1, {}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            images = {}
            for node in scene.graph.nodes_geometry:
                T, gname = scene.graph[node]
                g = scene.geometry[gname]
                mat = g.visual.material
                if mat.name not in seen:
                    seen[mat.name] = True
                    kd = np.asarray(mat.baseColorFactor[:3] if mat.baseColorFactor is not None else [255] * 3, float) / 255
                    rough = 0.5 if mat.roughnessFactor is None else mat.roughnessFactor
                    mtl += [f"newmtl {mat.name}", "Kd " + " ".join(f"{x:.4f}" for x in kd), f"Ns {(1 - rough) * 900 + 10:.0f}", f"Pr {rough:.3f}",
                            f"Pm {mat.metallicFactor or 0:.3f}"]
                    if mat.baseColorTexture is not None:
                        raw = np.asarray(mat.baseColorTexture)
                        key = hash(raw[:: max(1, raw.shape[0] // 64)].tobytes())
                        if key not in images:
                            images[key] = f"texture_{len(images)}.png"
                            f = Path(tmp) / images[key]
                            mat.baseColorTexture.save(f)
                            z.write(f, images[key])
                        mtl.append(f"map_Kd {images[key]}")
                v = trimesh.transform_points(g.vertices, T)
                nr = g.vertex_normals @ T[:3, :3].T
                uv = getattr(g.visual, "uv", None)
                uv = np.zeros((len(v), 2)) if uv is None else uv
                lines.append(f"o {node}_{mat.name}")
                lines += [f"v {a:.5f} {b:.5f} {c:.5f}" for a, b, c in v]
                lines += [f"vt {a:.5f} {b:.5f}" for a, b in uv]
                lines += [f"vn {a:.4f} {b:.4f} {c:.4f}" for a, b, c in nr]
                lines.append(f"usemtl {mat.name}")
                lines += ["f " + " ".join(f"{i}/{i}/{i}" for i in t) for t in g.faces + n]
                n += len(v)
            z.writestr("vehicle.obj", "\n".join(lines))
            z.writestr("vehicle.mtl", "\n".join(mtl))
    return path
