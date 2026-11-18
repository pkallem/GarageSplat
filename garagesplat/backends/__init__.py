"""Backend registry. To add a model: subclass `Backend`, list it here."""
from ..memory import budget_gb
from .base import Backend, RawMesh
from .sf3d_mlx import StableFast3D
from .trellis2 import Trellis2
from .triposr import TripoSR

REGISTRY: dict[str, type[Backend]] = {b.name: b for b in (StableFast3D, TripoSR, Trellis2)}


def automatic(photos: int = 1) -> str:
    """Measured in docs/RESEARCH.md: SF3D is closer from one photo, TripoSR from several, and
    TripoSR needs less memory. TRELLIS.2 takes minutes, so it is only used on request."""
    if photos == 1 and StableFast3D.availability()[0] and budget_gb() >= StableFast3D.min_free_gb:
        return "sf3d"
    return "triposr"


def pick(name: str = "auto", photos: int = 1) -> Backend:
    if name == "auto":
        name = automatic(photos)
    cls = REGISTRY[name]
    ok, why = cls.availability()
    if not ok:
        raise RuntimeError(f"{cls.label} is not available: {why}")
    return cls()


__all__ = ["Backend", "RawMesh", "REGISTRY", "StableFast3D", "Trellis2", "TripoSR", "automatic", "pick"]
