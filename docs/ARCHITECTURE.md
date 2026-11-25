# Architecture

One Python process serves the web page, runs one reconstruction at a time, and stores results in `data/projects/<id>`.

```
photos -> preprocess -> backend -> frame -> bundle -> semantics/surface/refine/wheels -> texture -> materials -> customise -> GLB / OBJ
          (vision)      (prior)            (cameras + shape)   (gated corrections)       (atlas)
```

| Step | Module | What it does |
| --- | --- | --- |
| Photo analysis | `preprocess.py`, `vision.py` | RF-DETR finds the vehicle and its neighbours, BiRefNet cuts it out, a car-parts RF-DETR labels 10 part classes. Viewpoint comes from which parts are visible. Blur, exposure and cropping become advice. |
| First shape | `backends/` | A pretrained single-image model turns the best photo into a rough mesh. |
| Vehicle frame | `frame.py` | Fragments removed, symmetry plane found, nose on +X. Front and rear wheels are made equal in size and level. |
| Cameras and shape | `pose.py`, `bundle.py` | Each photo is posed by render-and-compare. Then all cameras, width, height and a symmetric B-spline lattice are solved together against the outlines (Gauss-Newton, robust loss). |
| Corrections | `surface.py`, `refine.py`, `wheels.py` | Symmetric completion, panel smoothing, the refinement loop, and four round wheels described by five numbers. Each reports before/after scores and is kept or rejected. |
| Texture | `texture.py`, `materials.py` | Depth-tested projection, per-photo colour gains, two-band blending, mirroring, tone completion, highlight compression, paint and chrome masks. Every texel keeps its origin: observed, mirrored or guessed. |
| Export and looks | `customise.py`, `gltf.py` | Applies a look to a copy. `Viewer.ts` runs the same repaint formula in a shader, so preview and export agree. |

## Conventions

- Vehicle frame: +X nose, +Y the vehicle's left, +Z up, length 2. Camera azimuth 0 looks at the front, 90 at the left side.
- GLB: +Y up, nose on +Z, metres. Photos carry no absolute scale, so 4.5 m length is assumed.
- GLB nodes: `Body`, `WheelWells`, `Wheel_{front,rear}_{left,right}`. Ride height moves the body and leaves the wheels.

## Accept or reject

Geometry corrections go through `Reconstruction.decide` or `refine.improve`. An edit fitted to one photo is judged on the other photos, because judging it on its own photo rewards overfitting (see [RESEARCH.md](RESEARCH.md)). Rebuilding the wheels may cost up to two points of outline overlap: a deliberate trade for wheels that are round and separable.

Two steps are not gated: rectifying the first shape, which happens before any camera is known, and colour completion, which only touches texels no photo saw.

## Memory

`memory.py` reads free memory, not installed memory. `fit_to_memory` lowers texture size, mesh density and grid resolution when other apps need the machine. Models load one at a time and are released before the next. The peak is measured on every run and stored in `report.json`.

## Hosted showroom

`npm run build:showroom` compiles the same viewer with `VITE_DEMO=1`. It reads finished cars from `showroom/` as plain files and has no server, uploads or models. `scripts/make_showroom.py` collects the files from local builds in `data/`.

## Adding a backend

Subclass `Backend` in `backends/base.py`, return a `RawMesh` (Z up, conditioning camera on +X), and add it to `REGISTRY`. Everything after the first shape is independent of the backend.

## Local API safety

The server binds to 127.0.0.1, refuses other `Host` and `Origin` headers, limits uploads to six images of 40 MB, and only serves a fixed list of file names. Replies from the optional vision model are parsed against a fixed list of tools and parts.
