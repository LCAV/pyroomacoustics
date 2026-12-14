"""Stateless 3D room acoustics simulation engine and configuration types."""

from .config import ISMConfig, RayTracingConfig, RIRConfig
from .geometry import AnechoicGeometry, RoomGeometry, ShoeBoxGeometry
from .ism import compute_ism_rir
from .medium import Medium
from .plotting import plot_rir, plot_scene
from .result import ISMPaths, ReflectionPath, RIRResult
from .rt import compute_rt_rir
from .simulator import Simulator, compute_rir
from .transducers import Microphone, Source, normalize_microphones, normalize_sources
from .validation import (
    GeometryValidationReport,
    orient_mesh,
    orient_walls,
    validate_mesh,
    validate_walls,
)

__all__ = [
    "AnechoicGeometry",
    "GeometryValidationReport",
    "ISMConfig",
    "ISMPaths",
    "Medium",
    "Microphone",
    "RIRConfig",
    "RIRResult",
    "RayTracingConfig",
    "ReflectionPath",
    "RoomGeometry",
    "ShoeBoxGeometry",
    "Simulator",
    "Source",
    "compute_ism_rir",
    "compute_rir",
    "compute_rt_rir",
    "normalize_microphones",
    "normalize_sources",
    "orient_mesh",
    "orient_walls",
    "plot_rir",
    "plot_scene",
    "validate_mesh",
    "validate_walls",
]
