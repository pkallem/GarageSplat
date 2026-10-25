"""Interchangeable single-image reconstruction backends.

A backend turns one RGBA cut-out into a `RawMesh`. Everything after that (pose fitting,
texturing, semantics, export) is backend independent.

World frame convention for all backends: Z up, and the conditioning camera sits on the
+X axis looking towards the origin with +Y to its right.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass
class RawMesh:
    vertices: np.ndarray  # (V,3) float
    faces: np.ndarray  # (F,3) int, counter-clockwise outward
    colors: np.ndarray  # (V,3) float sRGB in [0,1]: the generative appearance prior
    camera_distance: float
    camera_fovy_deg: float
    meta: dict = field(default_factory=dict)


class Backend(ABC):
    name: str
    label: str
    license: str
    min_free_gb: float  # refuse to start below this much free memory

    @classmethod
    @abstractmethod
    def availability(cls) -> tuple[bool, str]:
        """(usable now, human readable reason / setup hint)."""

    @abstractmethod
    def reconstruct(self, cutout: Image.Image, resolution: int) -> RawMesh:
        """`cutout` is a square RGBA image with the vehicle filling ~85% of the frame."""

    def unload(self) -> None:
        """Free weights. Called before the next heavy model is loaded."""
