"""End-to-end measurements. Runs one reconstruction at a time so memory figures are meaningful.

    PYTHONPATH=. uv run --no-sync python eval/benchmark.py truth     # synthetic car, true 3D error
    PYTHONPATH=. uv run --no-sync python eval/benchmark.py heldout   # real cars, photos never shown to the model
    PYTHONPATH=. uv run --no-sync python eval/benchmark.py presets   # time and memory per preset

Add --engine=sf3d to test another backend, and --reuse to score existing runs again without rebuilding them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from eval.synthetic import generate, geometry_error, slot
from garagesplat import evaluate
from garagesplat.pipeline import METRES, Reconstruction, Report
from garagesplat.pose import locate
from garagesplat.preprocess import load_photo, prepare
from garagesplat.render import Scene

OUT = Path("eval/out")
ENGINE = next((a.split("=")[1] for a in sys.argv if a.startswith("--engine=")), "triposr")
PHOTOS = Path("examples/photos")
TESLA = ["tesla_front", "tesla_front_left", "tesla_left", "tesla_rear", "tesla_rear_right"]


def run(name, photos, slots=None, preset="balanced"):
    folder = OUT / "runs" / (name if ENGINE == "triposr" else f"{ENGINE}_{name}")
    if "--reuse" in sys.argv and (folder / "report.json").exists():
        return folder, Report(**json.loads((folder / "report.json").read_text()))
    return folder, Reconstruction(folder, preset, ENGINE).run(photos, slots)


def merged(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh", process=False)
    m.vertices = np.asarray(m.vertices)[:, [2, 0, 1]] / METRES  # back to the vehicle frame
    return m


def truth() -> list[dict]:
    car, files = generate(OUT / "synth0")
    rows = []
    for names in (["front_left"], ["front_left", "rear_right"], ["front_left", "left", "rear", "rear_right"], ["front_left", "left", "rear", "rear_right", "front", "right"]):
        folder, rep = run(f"truth{len(names)}", [(n, files[n]) for n in names], [slot(n) for n in names])
        row = {"photos": len(names), "seconds": rep.seconds}
        for stage in ("initial", "refined"):
            m = merged(folder / f"{stage}.glb")
            e = geometry_error(np.asarray(m.vertices), np.asarray(m.faces), car[0], car[1])
            row[stage] = {"chamfer_pct": round(e["chamfer_pct"], 3), "f1_1pct": round(e["f1_1pct"], 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def heldout() -> list[dict]:
    """Rebuild without one photo, pose that photo against each result, compare."""
    rows = []
    cases = [(TESLA, "tesla_left"), (TESLA, "tesla_front"), (["mx5_front_right", "mx5_right", "mx5_rear_right"], "mx5_right")]
    for names, hidden in cases:
        use = [n for n in names if n != hidden]
        folder, rep = run(f"without_{hidden}", [(n, PHOTOS / f"{n}.jpg") for n in use])
        view = prepare([(hidden, load_photo(PHOTOS / f"{hidden}.jpg"))])[0]
        row = {"hidden": hidden, "seconds": rep.seconds}
        for stage in ("initial", "refined"):
            m = merged(folder / f"{stage}.glb")
            scene = Scene(np.asarray(m.vertices), np.asarray(m.faces))
            pose = locate(scene, view, None)
            row[stage] = {"iou": round(pose.iou, 3), **{k: round(x, 3) for k, x in evaluate.appearance(painter(folder / f"{stage}.glb", scene), view, pose).items()}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def vertex_colors(path: Path) -> np.ndarray | None:
    raw = path.read_bytes()
    n = int.from_bytes(raw[12:16], "little")
    j, blob = json.loads(raw[20 : 20 + n]), raw[28 + n :]
    for mesh in j["meshes"]:
        for prim in mesh["primitives"]:
            if "COLOR_0" in prim["attributes"]:
                a = j["accessors"][prim["attributes"]["COLOR_0"]]
                width = {"VEC3": 3, "VEC4": 4}[a["type"]]
                kind, scale = {5126: (np.float32, 1), 5121: (np.uint8, 255), 5123: (np.uint16, 65535)}[a["componentType"]]
                start = j["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
                return (np.frombuffer(blob, kind, a["count"] * width, start).reshape(-1, width)[:, :3] / scale).astype(np.float32)
    return None


def painter(path: Path, scene: Scene):
    """Render a GLB's own base colours with the evaluation ray caster."""
    s, blocks = trimesh.load(path, process=False), []
    for node in s.graph.nodes_geometry:  # same order as force="mesh"
        g = s.geometry[s.graph[node][1]]
        if g.visual.kind == "texture" and g.visual.material.baseColorTexture is not None:
            tex = np.asarray(g.visual.material.baseColorTexture.convert("RGB"), np.float32) / 255
            uv = g.visual.uv[g.faces]
            blocks.append((len(g.faces), tex, uv, None))
        else:
            stored = vertex_colors(path)  # trimesh drops these when a material is present
            if stored is not None and len(stored) == len(g.vertices):
                c = stored[g.faces]
            else:
                c = np.full((len(g.faces), 3, 3), 0.02, np.float32)
            blocks.append((len(g.faces), None, None, c))
    starts = np.cumsum([0] + [b[0] for b in blocks])

    def render(cam, size):
        r = scene.raster(cam, size)
        m, img = r["mask"], np.ones((size, size, 3), np.float32)
        face, bary = r["face"][m], scene.bary(r["face"][m], r["pos"][m])
        col = np.zeros((len(face), 3), np.float32)
        for i, (n, tex, uv, vc) in enumerate(blocks):
            k = (face >= starts[i]) & (face < starts[i + 1])
            local = face[k] - starts[i]
            if tex is None:
                c = np.einsum("ij,ijk->ik", bary[k], vc[local])
                col[k] = np.clip(c, 0, 1) ** (1 / 2.2) if vc.max() > 0.03 else c
            else:
                p = np.einsum("ij,ijk->ik", bary[k], uv[local])  # trimesh flips V on load
                h, w = tex.shape[:2]
                col[k] = tex[np.clip(((1 - p[:, 1]) * h).astype(int), 0, h - 1), np.clip((p[:, 0] * w).astype(int), 0, w - 1)]
        img[m] = col
        return img, m
    return render


def presets() -> list[dict]:
    rows = []
    for preset in ("quick", "balanced", "high"):
        _, rep = run(f"preset_{preset}", [(n, PHOTOS / f"{n}.jpg") for n in TESLA], preset=preset)
        t = {s["name"]: s["seconds"] for s in rep.stages}
        rows.append({"preset": preset, "first_shape_s": round(t["Photo analysis"] + t["Initial 3D shape"], 1), "total_s": rep.seconds, "memory": rep.memory,
                     "metrics": {k: round(v, 3) for k, v in rep.metrics["refined"].items()}, "stages": t})
        print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == "__main__":
    kind = sys.argv[1]
    result = {"truth": truth, "heldout": heldout, "presets": presets}[kind]()
    (OUT / f"{kind}_{ENGINE}.json").write_text(json.dumps(result, indent=1))
