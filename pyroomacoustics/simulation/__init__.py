"""Stateless 3D room acoustics simulation engine and configuration types."""

from .config import DynamicConfig, ISMConfig, RayTracingConfig, RIRConfig
from .dynamic import DynamicResult
from .geometry import AnechoicGeometry, RoomGeometry, ShoeBoxGeometry
from .ism import compute_ism_rir
from .medium import Medium
from .noise import (
    ColoredNoise,
    DiffuseNoise,
    Noise,
    WhiteNoise,
    compute_power,
    compute_rms,
    compute_snr,
    mix_signal_noise,
    scale_signal,
)
from .plotting import plot_rir, plot_scene
from .result import ISMPaths, ReflectionPath, RenderResult, RIRResult
from .rt import compute_rt_rir
from .simulator import Simulator, compute_dynamic, compute_rir
from .trajectory import Trajectory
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
    "ColoredNoise",
    "DiffuseNoise",
    "DynamicConfig",
    "DynamicResult",
    "GeometryValidationReport",
    "ISMConfig",
    "ISMPaths",
    "Medium",
    "Microphone",
    "Noise",
    "RIRConfig",
    "RIRResult",
    "RayTracingConfig",
    "ReflectionPath",
    "RenderResult",
    "RoomGeometry",
    "ShoeBoxGeometry",
    "Simulator",
    "Source",
    "Trajectory",
    "WhiteNoise",
    "compute_dynamic",
    "compute_ism_rir",
    "compute_power",
    "compute_rir",
    "compute_rms",
    "compute_rt_rir",
    "compute_snr",
    "mix_signal_noise",
    "normalize_microphones",
    "normalize_sources",
    "orient_mesh",
    "orient_walls",
    "plot_rir",
    "plot_scene",
    "scale_signal",
    "validate_mesh",
    "validate_walls",
]
