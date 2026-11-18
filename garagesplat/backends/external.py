"""Pinned checkouts of third-party ports that are not on PyPI."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("GARAGESPLAT_THIRD_PARTY", Path(__file__).resolve().parents[2] / "third_party"))
PINS = {
    "stable-fast-3d-mlx": ("https://github.com/bahaehmimdi/stable-fast-3d-mlx", "ac426cda2f50f5b31ed3818670ee2d426decee22"),
    "trellis2mlx": ("https://github.com/lyonsno/trellis2mlx", "2dfe60bd91855f852eacda175242ac95d76dc971"),
}


def checkout(name: str) -> Path:
    url, rev = PINS[name]
    path = ROOT / name
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        for cmd in (["init", "-q"], ["remote", "add", "origin", url]):
            subprocess.run(["git", "-C", str(path), *cmd], check=True)
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != rev:
        subprocess.run(["git", "-C", str(path), "fetch", "-q", "--depth", "1", "origin", rev], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "-q", rev], check=True)
    return path
