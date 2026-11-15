"""End-to-end reconstruction. Each step reports progress; geometry edits must pass a measured check."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import evaluate, materials, refine, semantics, surface, texture, wheels
from .backends import pick
from .bundle import solve
from .frame import LENGTH, clean, rectify_wheelbase, symmetry_yaw, to_vehicle_frame
from .gltf import Writer, to_yup
from .memory import Monitor, available_gb, budget_gb, release
from .preprocess import choose_primary, load_photo, prepare
from .render import Camera, Scene

METRES = 4.5 / LENGTH  # nominal scale: photographs carry no absolute size


@dataclass(frozen=True)
class Preset:
    label: str
    resolution: int
    faces: int
    texture: int
    solve_rounds: int
    checks: int = 4  # refinement loop budget


PRESETS = {
    "quick": Preset("Quick preview", 192, 18_000, 1024, 1, 0),
    "balanced": Preset("Balanced", 256, 40_000, 2048, 2),
    "high": Preset("High quality", 320, 80_000, 4096, 2, 8),
}


def fit_to_memory(p: Preset, free_gb: float) -> tuple[Preset, list[str]]:
    """Step quality down when other apps are using the machine."""
    notes, d = [], asdict(p)
    if free_gb < 5 and d["texture"] > 2048:
        d["texture"], d["faces"] = 2048, min(d["faces"], 40_000)
        notes.append("Texture limited to 2K: memory is tight")
    if free_gb < 2.5:
        d["texture"], d["resolution"], d["faces"] = 1024, min(d["resolution"], 192), min(d["faces"], 18_000)
        notes.append("Running at preview quality: very little memory is free")
    return Preset(**d), notes


@dataclass
class Report:
    preset: str
    backend: str = ""
    primary: str = ""
    stages: list[dict] = field(default_factory=list)
    refinements: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    views: list[dict] = field(default_factory=list)
    memory: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    paint: list[float] = field(default_factory=list)
    wheels: dict | None = None
    seconds: float = 0.0


class Reconstruction:
    def __init__(self, out: Path, preset: str = "balanced", backend: str = "auto",
                 progress: Callable[[str, float, dict], None] = lambda *a: None, vision_model: bool = False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.preset, notes = fit_to_memory(PRESETS[preset], available_gb())
        self.report = Report(preset, notes=notes)
        self.backend_name, self._progress = backend, progress
        self.vision_model = vision_model
        self._t0 = self._mark = time.perf_counter()

    # -- bookkeeping -------------------------------------------------------------------------
    def say(self, text: str, frac: float, **extra) -> None:
        self._progress(text, frac, extra)

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.report.stages.append({"name": name, "seconds": round(now - self._mark, 2)})
        self._mark = now

    def decide(self, name: str, before: dict, after: dict, gain: float, tolerance: float = 0.0, detail: str = "") -> bool:
        """The gate every geometry correction goes through."""
        ok = gain >= -tolerance
        r = lambda d: {k: round(v, 4) for k, v in d.items()}
        self.report.refinements.append({"step": name, "accepted": bool(ok), "before": r(before), "after": r(after), "detail": detail})
        return ok

    # -- main --------------------------------------------------------------------------------
    def run(self, photos: list[tuple[str, Path]], slots: list[str | None] | None = None) -> Report:
        with Monitor() as mon:
            self._run(photos, slots)
        self.report.seconds = round(time.perf_counter() - self._t0, 1)
        p = mon.peak
        self.report.memory = {"peak_process_gb": round(p.process_gb, 2), "least_free_gb": round(p.min_available_gb, 2),
                              "swap_growth_gb": round(p.swap_growth_gb, 2)}
        (self.out / "report.json").write_text(json.dumps(asdict(self.report), indent=1))
        return self.report

    def _run(self, photos, slots) -> None:
        rep, P = self.report, self.preset
        views = prepare([(n, load_photo(p)) for n, p in photos], lambda s, f: self.say(s, 0.02 + 0.13 * f), slots)
        rep.views = [{"name": v.name, "facing": v.facing, "quality": v.quality, "warnings": v.warnings} for v in views]
        ok = [i for i, v in enumerate(views) if v.quality["score"] > 0]
        if not ok:
            raise ValueError("No vehicle was found in these photos.")
        views = [views[i] for i in ok]
        pi = choose_primary(views)
        rep.primary = views[pi].name
        self.lap("Photo analysis")

        # 1. generative prior from the best photo
        engine = pick(self.backend_name, len(views))
        if budget_gb() < engine.min_free_gb:
            rep.notes.append(f"Only {available_gb():.1f} GB free: reconstruction may be slow")
        self.say("Generating the first 3D shape", 0.18)
        try:
            raw = engine.reconstruct(views[pi].cutout(), P.resolution)
        except Exception as e:
            if self.backend_name != "auto" or engine.name == "triposr":
                raise
            rep.notes.append(f"{engine.label} failed ({type(e).__name__}); used TripoSR instead")
            engine.unload()
            engine = pick("triposr")
            raw = engine.reconstruct(views[pi].cutout(), P.resolution)
        rep.backend = engine.label
        engine.unload()
        V, F, C, removed = clean(raw.vertices, raw.faces, raw.colors)
        if removed:
            rep.refinements.append({"step": "Remove floating fragments", "accepted": True, "before": {}, "after": {}, "detail": f"{removed} removed"})
        hint = views[pi].azimuth_hint or 0.0
        yaw, _ = symmetry_yaw(V, F, -hint, 35)
        V, _ = to_vehicle_frame(V, yaw)
        self._export_raw(V, F, C)
        self.lap("Initial 3D shape")
        self.say("First shape ready, refining", 0.35, preview="initial.glb")

        # 2. parts, cameras and proportions
        lab, _ = semantics.label_renders(Scene(V, F), C)
        release()
        V, info = rectify_wheelbase(V, F, lab, semantics.C["wheel"])
        if info:
            rep.refinements.append({"step": "Equalise wheels and level the car", "accepted": True, "before": {}, "after": {},
                                    "detail": f"front wheels were {info['wheel_ratio']}x the rear"})
        self.say("Matching photos to the shape", 0.42)
        base_scene = Scene(V, F)
        from .pose import locate
        first = [locate(base_scene, v, lab) for v in views]
        base = evaluate.silhouettes(base_scene, views, [type(p)(p.camera, p.iou, True) for p in first], lab)
        look0 = evaluate.mean_appearance(evaluate.coloured(base_scene, C), views, [type(p)(p.camera, p.iou, True) for p in first])
        sol, stretch = solve(V, F, views, lab, rounds=P.solve_rounds)
        poses = sol.poses
        for d, v, p in zip([r for r in rep.views if r["quality"]["score"] > 0], views, poses):
            d.update(iou=round(p.iou, 3), used=bool(p.reliable), azimuth=round(p.camera.azimuth % 360, 1))
        after = evaluate.silhouettes(Scene(sol.vertices, F), views, poses, lab)
        if self.decide("Match proportions to photos", base, after, after["iou"] - base["iou"], 0.01, f"length x{stretch:.2f}"):
            vert = sol.vertices
        else:
            vert, poses = V, first
        if not any(p.reliable for p in poses):
            best = int(np.argmax([p.iou for p in poses]))
            poses[best].reliable = True
            rep.notes.append("Photos could not be aligned precisely; expect softer detail")
        self.lap("Camera and shape solve")

        # 3. geometry corrections, each gated by the photographs
        self.say("Correcting the bodywork", 0.58)
        v, f, lab = self._correct(vert, F, lab, views, poses)
        v, poses = self._refine(v, f, lab, poses, views, vert, C)
        ws = self._wheels(v, f, views, poses)
        if ws:
            keep = ~wheels.carve(v, f, lab, ws)
            f, lab = f[keep], lab[keep]
            v = wheels.trim_arches(v, f, ws)
        self.lap("Geometry corrections")

        # 4. appearance
        self.say("Unwrapping the surface", 0.68)
        smooth_n = surface.vertex_normals(surface.taubin(v, f, 30), f)
        vm, fi, uv = surface.unwrap(v, f, P.texture)
        self.lap("UV unwrap")
        self.say("Projecting the photographs", 0.80)
        va, na = v[vm], smooth_n[vm]
        scene = self._occluded_scene(va, fi, ws)
        tm = texture.rasterise_uv(va, fi, uv, surface.vertex_normals(v, f)[vm], P.texture)
        baked = texture.bake(scene, tm, views, poses, vert, C, lab, pi)
        baked.color = materials.complete_unseen(baked.color, baked.labels, baked.provenance, tm)
        paint = materials.analyse_paint(baked.color, baked.labels, baked.provenance, tm)
        baked.color = materials.suppress_highlights(baked.color, paint)
        mat = materials.face_materials(baked.labels, paint, baked.color, tm, len(fi))
        rep.paint = [round(float(x), 4) for x in paint.color]
        self.lap("Photo texturing")

        # 5. results
        self.say("Saving the model", 0.93)
        body = Scene(va, fi)
        look = evaluate.mean_appearance(evaluate.textured(body, uv, baked.color), views, poses)
        rep.metrics = {"initial": {**base, **look0}, "refined": {**evaluate.silhouettes(self._full_scene(v, f, ws), views, poses), **look}}
        rep.coverage = self._visible_coverage(body, uv, baked.provenance)
        rep.wheels = ws.to_dict() if ws else None
        self._export(va, na, uv, fi, mat, baked, paint, ws, views, poses)
        self.lap("Export")
        self.say("Done", 1.0)

    # -- steps -------------------------------------------------------------------------------
    def _correct(self, vert, F, lab, views, poses):
        v, f = surface.simplify(vert, F, self.preset.faces)
        lab = lab[cKDTree(vert[F].mean(1)).query(v[f].mean(1))[1]]
        lab = semantics.photo_labels(v, f, views, poses, lab)
        now = evaluate.silhouettes(Scene(v, f), views, poses, lab)

        def attempt(name, w, tol, detail=""):
            nonlocal v, now
            m = evaluate.silhouettes(Scene(w, f), views, poses, lab)
            if self.decide(name, now, m, m["iou"] - now["iou"], tol, detail):
                v, now = w, m

        w, share = surface.symmetrise(v, f, poses)
        attempt("Complete the unseen side by symmetry", w, 0.004, f"{share:.0%} of the surface")
        attempt("Smooth body panels", surface.smooth_panels(v, f, lab), 0.004)
        lab = semantics.photo_labels(v, f, views, poses, lab)
        return v, f, semantics.unify_roof(v, f, semantics.fill_labels(v, f, lab))

    def _refine(self, v, f, lab, poses, views, vert, C):
        """Render, compare, correct, re-measure (see refine.py)."""
        m, budget = refine.Model(v, f, lab, poses), self.preset.checks
        if not budget:
            return v, poses
        if self.vision_model:
            if budget_gb() < 3.5:
                self.report.notes.append("Vision model skipped: memory is tight")
            else:
                self.say("Asking the vision model for a second opinion", 0.62)
                reviewer = refine.Reviewer()
                col = C[cKDTree(vert).query(v)[1]]
                m, log = refine.improve(m, views, lambda x, tried: reviewer.propose(x, col, views, tried), 3)
                reviewer.close()
                self.report.refinements += log
        m, log = refine.improve(m, views, lambda x, tried: refine.propose_from_metrics(x, views, tried), budget)
        self.report.refinements += log
        return m.v, m.poses

    def _wheels(self, v, f, views, poses):
        ws = wheels.fit(v, views, poses)
        if ws is None:
            self.report.refinements.append({"step": "Rebuild round wheels", "accepted": False, "before": {}, "after": {}, "detail": "wheels not visible clearly enough"})
            return None
        before = evaluate.silhouettes(Scene(v, f), views, poses)
        after = evaluate.silhouettes(self._full_scene(v, f[~wheels.carve(v, f, np.zeros(len(f)), ws)], ws), views, poses)
        # Up to two points of outline are traded for wheels that are truly round and separable.
        ok = self.decide("Rebuild round wheels", before, after, after["iou"] - before["iou"], 0.02, f"mask overlap {ws.iou:.2f}")
        return ws if ok else None

    def _wheel_parts(self, ws):
        """World-space (vertices, faces) of the four wheels and the wells behind them."""
        m = wheels.wheel_mesh(ws, 0.8, 32)
        out = [wheels.wells(ws, 0.5)]
        for c in ws.centres().values():
            s = np.sign(c[1])
            out.append((m["v"] * np.array([s, s, 1.0]) + c, m["f"]))
        return out

    def _full_scene(self, v, f, ws) -> Scene:
        if ws is None:
            return Scene(v, f)
        vs, fs, n = [v], [f], len(v)
        for a, b in self._wheel_parts(ws):
            vs.append(a)
            fs.append(b + n)
            n += len(a)
        return Scene(np.concatenate(vs), np.concatenate(fs))

    _occluded_scene = _full_scene  # wheels must block photo projection onto the arches behind them

    @staticmethod
    def _visible_coverage(scene, uv, prov) -> dict:
        """Share of the surface seen from normal viewing angles, by provenance."""
        cnt = np.zeros(3)
        for az in np.arange(0, 360, 45):
            r = scene.raster(Camera(az, 14, 0, 5.5, 26, target=(0, 0, 0.3)), 200)
            m = r["mask"]
            b = scene.bary(r["face"][m], r["pos"][m])
            p = np.einsum("ij,ijk->ik", b, uv[scene.f[r["face"][m]]])
            S = prov.shape[0]
            k = prov[np.clip(((1 - p[:, 1]) * S).astype(int), 0, S - 1), np.clip((p[:, 0] * S).astype(int), 0, S - 1)]
            cnt += np.bincount(k, minlength=3)[:3]
        cnt /= cnt.sum()
        return {"observed": round(cnt[2], 3), "inferred": round(cnt[1], 3), "uncertain": round(cnt[0], 3)}

    # -- files -------------------------------------------------------------------------------
    def _export_raw(self, v, f, c) -> None:
        v = v - np.array([0, 0, np.percentile(v[:, 2], 0.1)])
        w = Writer({"stage": "initial"})
        m = w.material("Initial", preset="Trim", double=True)
        w.node("Initial", w.mesh("Initial", to_yup(v) * METRES, to_yup(surface.vertex_normals(v, f)), None, [(f, m)], np.clip(c, 0, 1) ** 2.2))
        w.save(self.out / "initial.glb")

    def _export(self, v, n, uv, f, mat, baked, paint, ws, views, poses) -> None:
        o = self.out
        S = baked.color.shape[0]
        Image.fromarray((baked.color * 255 + 0.5).astype(np.uint8)).save(o / "albedo.png")
        masks = np.zeros((S, S, 3), np.uint8)
        masks[..., 0] = np.clip(paint.mask, 0, 1) * 255
        masks[..., 1] = (baked.labels == materials.L["glass"]) * 255
        masks[..., 2] = np.clip(paint.chrome, 0, 1) * 255
        Image.fromarray(masks).save(o / "masks.png")
        colours = np.array([[214, 72, 60], [232, 178, 60], [66, 160, 98]], np.uint8)
        Image.fromarray(colours[baked.provenance]).resize((1024, 1024), Image.NEAREST).save(o / "provenance.png")
        arrays = dict(v=v, n=n, uv=uv, f=f, mat=mat)
        if ws:
            for axle in ("front", "rear"):
                got = wheels.rim_texture(ws, axle, views, poses)
                other = None if got else wheels.rim_texture(ws, "rear" if axle == "front" else "front", views, poses)
                tex = (got or other)[0]
                Image.fromarray((tex * 255).astype(np.uint8)).save(o / f"wheel_{axle}.png")
                arrays[f"ratio_{axle}"] = np.array(wheels.rim_ratio(tex))
        # Stand the vehicle on the floor. Done last: the cameras refer to the solved frame.
        floor = ws.ground if ws else float(np.percentile(v[:, 2], 0.1))
        arrays["v"] = v - np.array([0, 0, floor])
        if ws:
            ws.ground = 0.0
            self.report.wheels = ws.to_dict()
        np.savez_compressed(o / "model.npz", **arrays)
        meta = {"paint": self.report.paint, "wheels": ws.to_dict() if ws else None, "metres": METRES}
        (o / "model.json").write_text(json.dumps(meta))
        from .customise import Look, export_glb
        export_glb(o, o / "refined.glb", Look())
