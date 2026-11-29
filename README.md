<div align="center">

<a href="https://garagesplat.vercel.app"><img src="docs/media/hero.webp" width="100%" alt="GarageSplat. Walk around your car. Get it in 3D. A yellow Nissan Fairlady Z rebuilt from three photos turns beside the headline"></a>

# GarageSplat

**Turn a few photos of a car into a 3D model you can spin, restyle and export.**

Take one to six ordinary photos, wait under a minute, and see<br>
exactly which parts were photographed and which were guessed.

[![Type: photo to 3D](https://img.shields.io/badge/type-photo%20to%203D-ffb000)](#what-you-can-do)
[![Runs: on your Mac](https://img.shields.io/badge/runs-on%20your%20Mac-2ea44f)](#quick-start)
[![Photos: never uploaded](https://img.shields.io/badge/photos-never%20uploaded-2ea44f)](#why-you-can-trust-it)
[![Exports: GLB and OBJ](https://img.shields.io/badge/exports-GLB%20and%20OBJ-8a2be2)](#what-you-can-do)
[![Tests: 50](https://img.shields.io/badge/tests-50-6f42c1)](#development)
[![Status: prototype](https://img.shields.io/badge/status-prototype-orange)](#limits)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch on Metal](https://img.shields.io/badge/PyTorch-Metal-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Apple MLX](https://img.shields.io/badge/Apple-MLX-000000?logo=apple&logoColor=white)](pyproject.toml)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Three.js](https://img.shields.io/badge/Three.js-000000?logo=threedotjs&logoColor=white)](frontend/package.json)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)

[**Open the showroom**](https://garagesplat.vercel.app) · [What you can do](#what-you-can-do) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Results](#measured-results) · [Architecture](docs/ARCHITECTURE.md)

</div>

## Photo in, car out

One of the photos on the left, the finished model on the right. Open any of them in the [showroom](https://garagesplat.vercel.app) and turn it yourself.

<table>
<tr>
<td width="50%"><img src="showroom/z/photo.jpg" width="49%" alt="Photo of a yellow Nissan Fairlady Z"> <img src="showroom/z/render.jpg" width="49%" alt="3D model of the Fairlady Z"></td>
<td width="50%"><img src="showroom/gtr/photo.jpg" width="49%" alt="Photo of a green-grey Nissan GT-R T-spec"> <img src="showroom/gtr/render.jpg" width="49%" alt="3D model of the GT-R"></td>
</tr>
<tr>
<td><b><a href="https://garagesplat.vercel.app/#z">Nissan Fairlady Z</a></b> from three photos</td>
<td><b><a href="https://garagesplat.vercel.app/#gtr">Nissan GT-R T-spec</a></b> from four photos</td>
</tr>
<tr>
<td><img src="showroom/tesla/photo.jpg" width="49%" alt="Photo of a white Tesla Model 3"> <img src="showroom/tesla/render.jpg" width="49%" alt="3D model of the Model 3"></td>
<td><img src="showroom/mx5/photo.jpg" width="49%" alt="Photo of a dark green Mazda MX-5"> <img src="showroom/mx5/render.jpg" width="49%" alt="3D model of the MX-5"></td>
</tr>
<tr>
<td><b><a href="https://garagesplat.vercel.app/#tesla">Tesla Model 3</a></b> from five photos</td>
<td><b><a href="https://garagesplat.vercel.app/#mx5">Mazda MX-5</a></b> from three photos</td>
</tr>
</table>

## Try it in another colour

Paint, finish, wheels, window tint, chrome and ride height. Changes are live, and the original is never touched.

<img src="docs/media/restyle.webp" width="100%" alt="The GT-R changing from blue to red to orange, with new wheels, darker glass and a lower ride height">

## Rough first, right after

<table>
<tr>
<td width="50%" valign="top"><img src="docs/media/before-after.webp" width="100%" alt="A divider sliding between the first rough Tesla shape and the refined one"></td>
<td width="50%" valign="top"><img src="docs/media/what-is-real.webp" width="100%" alt="The MX-5 coloured green where photographed, yellow where mirrored and red where guessed"></td>
</tr>
<tr>
<td valign="top"><b>Before and after.</b> A pretrained model gives a rough shape in about 10 seconds. The rest of the time goes into matching it to your photos.</td>
<td valign="top"><b>What is real.</b> Green was photographed, yellow is mirrored from the other side, red is a guess.</td>
</tr>
</table>

## What you can do

| | Step | What happens |
|:-:|---|---|
| 📸 | **Upload** | Drop photos anywhere. Each finds its place around the car, with advice if it is blurry, dark or cropped |
| ⚙️ | **Generate** | Pick quick, balanced or high quality. A rough shape appears first and is then refined |
| 🔍 | **Inspect** | Orbit the car, compare before and after, and see where every surface came from |
| 🎨 | **Customize** | Try paint, wheels, tint, black trim and ride height, side by side with the original |
| 📦 | **Export** | Save a GLB, or an OBJ with textures, ready for other 3D tools |

## Why you can trust it

- **Your photos stay on your Mac.** Models are downloaded once. Nothing is uploaded.
- **Guesses are marked as guesses.** Each point on the car is recorded as photographed, mirrored or guessed.
- **Corrections have to earn their place.** Shape edits are scored against the photos and rejected if they make things worse.
- **Failures are published.** What did not work is written down next to what did, in the [research notes](docs/RESEARCH.md).

## How it works

```mermaid
flowchart LR
    p(["Your photos"]) --> a["Find the car<br/>and its parts"]
    a --> s["Rough shape<br/>from the best photo"]
    s --> c["Solve cameras<br/>and proportions"]
    c --> e["Mirror, smooth,<br/>rebuild wheels"]
    e --> q{"Still matches<br/>the photos?"}
    q -->|yes| t["Project photos<br/>onto the body"]
    q -->|no| r["Edit rejected"]
    t --> o(["3D car<br/>GLB and OBJ"])
    classDef hot fill:#ffb000,stroke:#ffb000,color:#111
    class p,o hot
```

A single-image model guesses a car's shape but gets its length wrong and smears the detail. GarageSplat keeps that guess only as a starting point. It works out where each photo was taken from, bends the shape until its outline agrees with all of them, rebuilds the wheels as true circles, and paints the car with the photos themselves.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Built with |
|---|---|
| **3D and vision** | ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![MLX](https://img.shields.io/badge/Apple_MLX-000000?style=for-the-badge&logo=apple&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white) ![Trimesh](https://img.shields.io/badge/Trimesh-27272a?style=for-the-badge) |
| **Models** | ![TripoSR](https://img.shields.io/badge/TripoSR-27272a?style=for-the-badge) ![Stable Fast 3D](https://img.shields.io/badge/Stable_Fast_3D-27272a?style=for-the-badge) ![RF-DETR](https://img.shields.io/badge/RF--DETR-27272a?style=for-the-badge) ![BiRefNet](https://img.shields.io/badge/BiRefNet-27272a?style=for-the-badge) |
| **App** | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white) ![React](https://img.shields.io/badge/React-20232a?style=for-the-badge&logo=react&logoColor=61DAFB) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white) ![Three.js](https://img.shields.io/badge/Three.js-000000?style=for-the-badge&logo=threedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white) |
| **Showroom** | ![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white) |

## Quick start

Needs an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/) and Node.js 20 or newer.

```bash
git clone https://github.com/pkallem/GarageSplat.git
cd GarageSplat
./scripts/setup.sh
uv run garagesplat serve
```

Open [127.0.0.1:8017](http://127.0.0.1:8017). The first car also downloads about 2.5 GB of models.

**Best photos:** four to six, the whole car in frame, with front and rear three-quarter views and a straight side view. If a photo lands in the wrong place around the car, correct it from its menu.

<details>
<summary><b>Command line</b></summary>

<br>

```bash
uv run garagesplat build front.jpg side.jpg rear.jpg -o out --preset balanced
uv run garagesplat build front.jpg side.jpg rear.jpg -o out --slots front-left,left,rear   # set viewpoints yourself
uv run garagesplat doctor                                                                 # check this Mac and its engines
```

</details>

<details>
<summary><b>Engines</b></summary>

<br>

| Engine | Best for | Setup |
|---|---|---|
| **TripoSR** | Two or more photos, less memory | None |
| **Stable Fast 3D** | A single photo, faster | Accept the licence at [huggingface.co/stabilityai/stable-fast-3d](https://huggingface.co/stabilityai/stable-fast-3d), then `uv run hf auth login`. 4 GB download, about 10 GB of memory |
| **TRELLIS.2** | Experimental, never run here | See `scripts/setup_trellis2.sh` |

Automatic picks between the first two by number of photos. Neither wins every time, so try both.

</details>

## Measured results

Measured on an Apple M6 with 24 GB of memory. It has not been tested on an M1 or a 16 GB Mac.

| Preset (five photos, TripoSR) | Rough shape | Finished | Peak memory |
|---|---|---|---|
| Quick | 10 s | 25 s | 6.6 GB |
| Balanced | 12 s | 41 s | 6.9 GB |
| High | 14 s | 74 s | 9.3 GB |

Average surface error on one synthetic car whose true shape is known, as a share of its length. Lower is better.

| Photos | TripoSR alone | GarageSplat |
|---|---|---|
| 1 | 3.1% | 2.2% |
| 2 | 3.1% | 1.3% |
| 4 | 3.1% | 0.9% |
| 6 | 3.1% | 0.7% |

On real photos held back from the model, outlines improved in two of three cases, but pixel similarity got worse in two of three. The samples are small. Methods, engine comparison and negative results: [docs/RESEARCH.md](docs/RESEARCH.md).

## Limits

<table>
<tr>
<td width="50%" valign="top"><img src="docs/media/mgb-rear.jpg" width="100%" alt="An MGB with a broken-looking tail"></td>
<td width="50%" valign="top"><img src="docs/media/gtr50.jpg" width="100%" alt="A GT-R50 with fused wheels, floating above the floor"></td>
</tr>
<tr>
<td valign="top"><b>Too few photos.</b> This MGB had two. Its tail is a mess.</td>
<td valign="top"><b>Things in the way.</b> This GT-R50 stood behind a rope. Its wheels fused and it floats.</td>
</tr>
</table>

- An end nobody photographed is a blurry guess. Turn the Fairlady Z around to see one.
- Viewpoints are not always recognised: 8 of the 13 newest example photos were placed correctly, and the two GT-Rs and the Fairlady Z were rebuilt with viewpoints set by hand.
- Windows are a flat picture. There is no interior.
- Wheel arches can look ragged, and some reflections stay in the paint.
- Photos carry no scale, so exports assume a 4.5 m car.

## Development

```bash
uv run pytest               # fast tests
uv run pytest -m models     # real models on real photos
cd frontend && npm run dev  # live reload, beside `garagesplat serve`
```

| Path | Contents |
|---|---|
| `garagesplat/` | Reconstruction pipeline, engines, local server and exporters |
| `frontend/` | The app, and the showroom built from the same viewer |
| `showroom/` | Finished cars shown on the hosted page |
| `eval/` | Benchmarks behind the numbers above |
| `examples/` | Test photos and their credits |
| `docs/` | Architecture and research notes |

## Documentation

| Read this | To learn |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | How the parts fit and how to add an engine |
| [Research notes](docs/RESEARCH.md) | Measurements, prior work and what failed |
| [Third-party licences](THIRD_PARTY.md) | Models and code this builds on |
| [Photo credits](examples/ATTRIBUTION.md) | Who took the example photos |

## Status and licence

GarageSplat is a **prototype**. The hosted showroom displays finished cars; building your own needs the Mac app.

The code is licensed under [Apache-2.0](LICENSE). Vendored TripoSR code stays under MIT, and each model keeps its own terms. Stable Fast 3D is free for commercial use only below US$1M annual revenue. Powered by Stability AI.

<sub>Photos from Wikimedia Commons: Nissan GT-R T-spec, Nissan GT-R50 and Nissan Fairlady Z by Kazyakuruma (CC BY-SA 4.0); Tesla Model 3 by Kazyakuruma (CC0); Mazda MX-5 by DieselFordMondeo (CC BY-SA 4.0); MG MGB by Aos.1905 (CC BY 4.0). Recordings, renders and 3D models made from CC BY-SA photos are shared under CC BY-SA 4.0. Not affiliated with any car maker.</sub>

---

<div align="center">

Built by [Pranav Kallem](https://github.com/pkallem)

</div>
