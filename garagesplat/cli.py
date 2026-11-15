from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(prog="garagesplat", description="Photos of a vehicle to a textured 3D model")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start the web app")
    s.add_argument("--port", type=int, default=8017)
    b = sub.add_parser("build", help="reconstruct from the command line")
    b.add_argument("photos", nargs="+", type=Path)
    b.add_argument("-o", "--out", type=Path, required=True)
    b.add_argument("--preset", default="balanced", choices=["quick", "balanced", "high"])
    b.add_argument("--backend", default="auto")
    b.add_argument("--slots", help="comma separated viewpoints, e.g. front-left,left,rear")
    b.add_argument("--vision-model", action="store_true", help="let a local vision model propose edits (experimental, see docs/RESEARCH.md)")
    sub.add_parser("doctor", help="check the machine and available models")
    a = p.parse_args()
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("garagesplat.server:app", host="127.0.0.1", port=a.port)
    elif a.cmd == "build":
        from .pipeline import Reconstruction
        slots = [x or None for x in a.slots.split(",")] if a.slots else None
        r = Reconstruction(a.out, a.preset, a.backend, lambda t, f, _: print(f"{f:4.0%} {t}", flush=True), a.vision_model)
        rep = r.run([(q.stem, q) for q in a.photos], slots)
        print(json.dumps({"seconds": rep.seconds, "metrics": rep.metrics, "coverage": rep.coverage, "memory": rep.memory}, indent=1))
    else:
        import platform

        import torch

        from .backends import REGISTRY
        from .memory import available_gb, budget_gb
        print(f"{platform.machine()} macOS {platform.mac_ver()[0]}, Metal: {torch.backends.mps.is_available()}")
        print(f"Free memory {available_gb():.1f} GB, usable without swapping {budget_gb():.1f} GB")
        for b in REGISTRY.values():
            ok, why = b.availability()
            print(f"[{'x' if ok else ' '}] {b.label}: {why}  ({b.license})")


if __name__ == "__main__":
    main()
