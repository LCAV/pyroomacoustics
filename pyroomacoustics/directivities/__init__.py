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

Here is a complete example simulating a shoebox room with a cardioid source and
a binaural dummy-head receiver (two co-located ears from the MIT KEMAR SOFA
database):

.. code-block:: python

    import pyroomacoustics as pra
    from pyroomacoustics.directivities import (
        Cardioid,
        DirectionVector,
        MeasuredDirectivityFile,
        Rotation3D,
    )

    fs = 16000
    geom = pra.ShoeBoxGeometry(
        [5.0, 3.0, 3.0],
        materials=pra.Material(energy_absorption=0.25, scattering=0.15),
    )

    # Directional cardioid source
    src_dir = Cardioid(DirectionVector(azimuth=-65, colatitude=90), gain=1.0)
    source = pra.Source([3.75, 2.13, 1.41], directivity=src_dir, name="talker")

    # Binaural dummy-head receiver from the built-in MIT KEMAR SOFA database
    hrtf = MeasuredDirectivityFile(
        path="mit_kemar_normal_pinna.sofa",
        fs=fs,
        interp_order=12,
        interp_n_points=1000,
    )
    orientation = Rotation3D([30.0], "z", degrees=True)  # 30 deg yaw
    dir_left = hrtf.get_mic_directivity("left", orientation=orientation)
    dir_right = hrtf.get_mic_directivity("right", orientation=orientation)

    # Pass both ears on a single Microphone so they are modeled as co-located
    head = pra.Microphone(
        [1.05, 1.74, 1.81],
        directivity=[dir_left, dir_right],
        name="kemar_head",
    )

    result = pra.compute_rir(
        geom,
        fs=fs,
        sources=source,
        mics=head,
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(),
        seed=0,
    )

    # result.rirs has shape (2, 1, n_samples): channel 0 = left, channel 1 = right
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
from .harmonics import RealSphericalHarmonicsDirectivity
from .histogram import SphericalHistogram
from .integration import robust_spherical_voronoi_areas, spherical_integral
from .measured import (
    MeasuredDirectivity,
    MeasuredDirectivityEnergyDistribution,
    MeasuredDirectivityFile,
)

__all__ = [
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
    "robust_spherical_voronoi_areas",
    "spherical_integral",
]
