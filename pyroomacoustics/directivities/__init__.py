# Directivity module that provides routines to use analytic and mesured directional
# responses for sources and microphones.
# Copyright (C) 2024  Robin Scheibler
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# You should have received a copy of the MIT License along with this program. If
# not, see <https://opensource.org/licenses/MIT>.
r"""
Real-world microphones and sound sources usually exhibit directional responses:
their impulse response (or frequency response) depends on the emission or
reception angle. A familiar example is the human head and outer ears — the left
ear is more sensitive to sounds arriving from the left than from the right, and
sounds arrive slightly earlier at the nearer ear.

This sub-module provides directional response models derived from
:py:class:`~pyroomacoustics.directivities.base.Directivity` that can be
attached to any :py:class:`~pyroomacoustics.simulation.transducers.Source` or
:py:class:`~pyroomacoustics.simulation.transducers.Microphone` in both static
(:py:func:`~pyroomacoustics.simulation.simulator.compute_rir`) and dynamic
(:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`) simulations.
"""

from .analytic import (
    Cardioid,
    CardioidEnergyDistribution,
    CardioidFamily,
    FigureEight,
    HyperCardioid,
    Omnidirectional,
    SubCardioid,
    cardioid_energy,
    cardioid_func,
)
from .base import Directivity
from .direction import DirectionVector, Rotation3D
from .harmonics import (
    AmbisonicsDecoder,
    RealSphericalHarmonicsDirectivity,
    compute_magls_decoder,
    real_sh_rotation_matrix,
)
from .histogram import SphericalHistogram
from .integration import robust_spherical_voronoi_areas, spherical_integral
from .measured import (
    MeasuredDirectivity,
    MeasuredDirectivityEnergyDistribution,
    MeasuredDirectivityFile,
)

__all__ = [
    "AmbisonicsDecoder",
    "Cardioid",
    "CardioidEnergyDistribution",
    "CardioidFamily",
    "DirectionVector",
    "Directivity",
    "FigureEight",
    "HyperCardioid",
    "MeasuredDirectivity",
    "MeasuredDirectivityEnergyDistribution",
    "MeasuredDirectivityFile",
    "Omnidirectional",
    "RealSphericalHarmonicsDirectivity",
    "Rotation3D",
    "SphericalHistogram",
    "SubCardioid",
    "cardioid_energy",
    "cardioid_func",
    "compute_magls_decoder",
    "real_sh_rotation_matrix",
    "robust_spherical_voronoi_areas",
    "spherical_integral",
]
