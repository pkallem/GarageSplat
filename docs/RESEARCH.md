# Research notes

**Question.** Does lightweight, identity-preserving reconstruction with automotive constraints improve geometry, appearance, consistency, completeness, time and memory over the unmodified single-image model?

**Short answer.** Geometry: yes with two or more photos, on the one car where true shape is known. Outlines in unseen photos: better in two of three cases. Pixel similarity in unseen photos: worse in two of three. The automatic refinement loop and the vision model added little or nothing.

All runs: Apple M6, 24 GB, macOS 27. **Nothing here was measured on an M1 with 16 GB.** Samples are tiny (one synthetic car, a handful of real ones), so treat every number as an indication.

## Prior work, and no novelty claim

- [DreamCar](https://arxiv.org/abs/2407.16988) already combines mirror symmetry, a car-specific generative prior and pose optimisation for reconstruction from one or a few images.
- [Vehicle Gaussian reconstruction from limited views](https://arxiv.org/abs/2609.08841) fills the unseen side by symmetry, and [Part-Level 3D Gaussian Vehicle Generation](https://arxiv.org/abs/2604.05070) produces vehicles with movable parts. [BRUM](https://arxiv.org/abs/2507.12095) reconstructs vehicles from sparse surround images.
- [BlenderAlchemy](https://arxiv.org/abs/2404.17672) and [BlenderGym](https://arxiv.org/abs/2504.01786) use render, compare, edit and select loops driven by vision-language models.

This was a short search, read mostly from abstracts, not a systematic review. GarageSplat is an engineering combination of known ideas. None of the systems above was run here, so there is no measured comparison with them.

## Baselines

| Baseline | Status |
| --- | --- |
| TripoSR, unmodified | Measured below ("raw") |
| Stable Fast 3D (MLX), unmodified | Measured in "Which engine" |
| TRELLIS.2 (MLX) | **Not measured.** Needs gated DINOv3 and about 17 GB. The port's authors report about 21 minutes on a 16 GB M2 Pro. Adapter untested. |

## True 3D error (synthetic car)

Khronos CarConcept rendered from known cameras, viewpoints given through the guided slots. Chamfer distance after similarity alignment, as % of vehicle length (lower is better). F1 at 1% (higher is better). Full pipeline, Balanced preset, TripoSR.

| Photos | Raw chamfer | GarageSplat chamfer | Raw F1 | GarageSplat F1 |
| --- | --- | --- | --- | --- |
| 1 | 3.14 | 2.17 | **0.425** | 0.363 |
| 2 | 3.15 | **1.32** | 0.425 | **0.607** |
| 4 | 3.15 | **0.93** | 0.425 | **0.658** |
| 6 | 3.15 | **0.73** | 0.425 | **0.776** |

With one photo the result is mixed. Width cannot be seen, so a typical proportion is assumed (width/length 0.42), and this concept car is far wider (0.58). The solver alone reached 1.43 on the same photo, which shows how loosely one photo constrains shape.

## Which engine

Same pipeline and photos, different first shape. Chamfer in % of vehicle length.

| | TripoSR | Stable Fast 3D |
| --- | --- | --- |
| Raw shape, 1 photo | 3.14 | **2.32** |
| Finished, 1 photo | 2.17 | **1.60** |
| Finished, 2 photos | **1.32** | 1.36 |
| Finished, 4 photos | **0.93** | 0.96 |
| Finished, 6 photos | **0.73** | 0.89 |
| Hidden Tesla side, outline / SSIM | 0.927 / 0.252 | **0.949 / 0.333** |
| Hidden Tesla front, outline / SSIM | **0.956 / 0.507** | 0.951 / 0.437 |
| Hidden MX-5 side, outline / SSIM | 0.915 / 0.317 | **0.938 / 0.419** |
| Quick / Balanced / High, five photos | 24.6 / 41.3 / 74.3 s | **23.2 / 30.0 / 53.0 s** |
| Peak process memory, Balanced | **6.9 GB** | 10.0 GB |

Results are mixed. Automatic uses Stable Fast 3D for one photo and TripoSR for several, a rule based on one synthetic car. The held-out real photos lean towards Stable Fast 3D in two of three cases, so it is worth trying both.

Against its own raw output, the pipeline with Stable Fast 3D improved held-out outlines in two of three cases and SSIM in two of three (raw: 0.810 / 0.317, 0.962 / 0.495, 0.880 / 0.410), while PSNR fell in two of three.

The MLX port as published peaked at 22.9 GB here because the whole encoder was evaluated as one graph. Evaluating it in stages at half precision brought that to about 9 GB, changing the encoder output by 0.1%.

## Photos the model never saw (real cars, TripoSR)

One photo is left out, the car is rebuilt, and the hidden photo is posed against each result.

| Hidden photo | Outline IoU raw / ours | SSIM raw / ours | PSNR raw / ours |
| --- | --- | --- | --- |
| Tesla, left side | 0.848 / **0.927** | **0.272** / 0.252 | **11.8** / 11.3 |
| Tesla, front | **0.959** / 0.956 | 0.470 / **0.507** | 12.4 / **14.3** |
| MX-5, right side | 0.889 / **0.915** | **0.384** / 0.317 | **14.5** / 12.8 |

Ours looks sharper to the eye, but the metrics do not reward it. A likely reason is that sharp detail a few pixels out of place scores below a blur; this was not tested separately. An early version of this table showed a large win for ours. That was a bug: the evaluator painted the baseline black.

On the photos used for reconstruction, SSIM rises from 0.34-0.37 to 0.66-0.82. That mostly shows the photos were projected back, not that new views are right.

## Time and memory (five photos, TripoSR)

| Preset | First shape | Finished | Peak process memory | Outline IoU | SSIM on input photos |
| --- | --- | --- | --- | --- | --- |
| Quick | 9.9 s | 24.6 s | 6.6 GB | 0.958 | 0.733 |
| Balanced | 11.9 s | 41.3 s | 6.9 GB | 0.950 | 0.757 |
| High | 13.9 s | 74.3 s | 9.3 GB | 0.954 | 0.752 |

Swap did not grow in these runs. High gives a denser mesh and a 4K texture, but does not measurably match the photos better.

## Negative results

- **Fitting outlines to the input photos made the real shape worse.** One photo: outline IoU 0.957 to 0.985, chamfer 1.52 to 1.60. Two photos: 1.31 to 1.38. The gate now judges such edits on the other photos. After that change true error never rose, and almost every outline edit was rejected.
- **The refinement loop therefore contributes little.** The joint camera-and-shape solver does nearly all the work.
- **Small vision models could not diagnose faults.** With four conditions (none, shifted, wavy, squashed) and chance at 25%, Qwen3-VL 2B scored 25% (n=40) and 4B scored 28% (n=32). Both answered "outline differs" almost always. The reviewer is off by default (`--vision-model`). Only one prompt style was scored this way.
- **Viewpoint detection failed on round taillights.** Of 13 Nissan photos, 8 were placed correctly. Rear views of both GT-Rs were read as fronts, which painted the tail onto the nose. Setting viewpoints by hand fixed it.
- **One car failed outright.** The GT-R50's side photo aligned poorly (outline 0.81) and was not used; its wheels stayed fused and the car floats. A rope barrier crosses that photo and is the likely cause, but this was not tested.
- **A softer shape lattice** gave the best outlines and a worse true shape.
- **Equalising the wheels** helped with one and two photos (solver chamfer 1.50 to 1.43, 1.11 to 1.06) and hurt with six (0.72 to 0.76). It stays on because it fixed floating rear wheels on real cars.
- **Assuming the prior is squashed along the camera axis** was tested and refuted.

## Reproduce

```
curl -L --create-dirs -o eval/data/CarConcept.glb https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CarConcept/glTF-Binary/CarConcept.glb
PYTHONPATH=. uv run python eval/benchmark.py truth      # also: heldout, presets
```

The fault-recognition test is `eval/reviewer.py`; the solver-only ablations were run with throwaway scripts that are not included.
