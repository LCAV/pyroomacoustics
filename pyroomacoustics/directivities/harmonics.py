# Copyright (C) 2026  Erik Fleischhauer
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
This class can be used to set Real Spherical Harmonics directivities.

Real Spherical Harmonics are used in the `Ambisonic file format
<https://en.wikipedia.org/wiki/Ambisonic_data_exchange_formats>`_,
which can be used to represent and restore a sound field at a given point.

Here is a simple example capturing a 2nd-order Ambisonics (9-channel) impulse
response using a single co-located :py:class:`~pyroomacoustics.simulation.transducers.Microphone`:

.. code-block:: python

    import numpy as np
    import pyroomacoustics as pra
    from pyroomacoustics.directivities import RealSphericalHarmonicsDirectivity
    from pyroomacoustics.directivities.harmonics import get_mn_in_acn_order

    order = 2
    azimuth = np.deg2rad(50)

    sh_dirs = [
        RealSphericalHarmonicsDirectivity(m, n)
        for m, n in zip(*get_mn_in_acn_order(order))
    ]
    ambisonic_mic = pra.Microphone([0.0, 0.0, 1.0], directivity=sh_dirs)

    result = pra.compute_rir(
        pra.AnechoicGeometry(),
        fs=16000,
        sources=[[np.cos(azimuth), np.sin(azimuth), 1.0]],
        mics=ambisonic_mic,
    )
    # result.rirs has shape (9, 1, n_samples) in ACN channel order
"""

import numpy as np
import scipy.special

from ..doa import cart2spher, spher2cart
from .base import Directivity
from .direction import Rotation3D


def get_mn_in_acn_order(degree):
    """
    Calculates the order-degree (m,n) pairs in the `Ambisonic Channel Number (ACN)
    <https://en.wikipedia.org/wiki/Ambisonic_data_exchange_formats>`_ format up to a given degree.

    Parameters
    ----------
    degree : int
        Maximum degree of the spherical harmonics.

    Returns
    -------
    all_m : ndarray
        Array of orders m in ACN order.
    all_n : ndarray
        Array of degrees n in ACN order.
    """
    all_m = np.array([j - i for i in range(0, degree + 1) for j in range(0, 2 * i + 1)])
    all_n = np.array([i for i in range(0, degree + 1) for _ in range(0, 2 * i + 1)])
    return all_m, all_n


def real_sph_harm(n, m, theta, phi, condon_shortley_phase=False):
    """
    Calculates the real spherical harmonics.

    Parameters
    ----------
    n : int
        Degree of the spherical harmonic.
    m : int
        Order of the spherical harmonic.
    theta : array_like
        Polar (colatitudinal) coordinate in radians.
    phi : array_like
        Azimuthal coordinate in radians.
    condon_shortley_phase : bool, optional
        If True, includes the Condon-Shortley phase factor (-1)^m. Default is False.

    Returns
    -------
    y_real : ndarray
        Real spherical harmonics evaluated at the given angles.
    """
    n = np.asarray(n)
    m = np.asarray(m)

    assert np.all(n >= 0), "Degree n must be non-negative."
    assert np.all(np.abs(m) <= n), "Order m must satisfy |m| <= n."

    try:
        ysh_complx = scipy.special.sph_harm_y(n, m, theta, phi)
    except AttributeError:
        # Deprecated since scipy v1.15.0.
        ysh_complx = scipy.special.sph_harm(m, n, phi, theta)

    y_real = np.empty_like(ysh_complx, dtype=np.float64)
    y_real[(m >= 0)] = np.real(ysh_complx[(m >= 0)])
    y_real[(m < 0)] = np.imag(ysh_complx[(m < 0)])

    if not condon_shortley_phase:
        # Cancel Condon-Shortley Phase (term (-1) ** m) by multiplying with (-1) ** m
        # In Rafaely's book, this step is not done
        mask = m != 0
        if np.any(mask):
            y_real[mask] *= np.sqrt(2) * np.array([-1.0]) ** m[mask]
        # In the formula, for m<0, |m| is used. We consider this by the use of the constraint.
        y_real[np.logical_and(m < 0, (m % 2) == 0)] = -y_real[
            np.logical_and(m < 0, (m % 2) == 0)
        ]

    return y_real


class RealSphericalHarmonicsDirectivity(Directivity):
    """
    A class for real spherical harmonic directivity patterns.

    Parameters
    ----------
    m: int
        Order of the spherical harmonic.
    n: int
        Degree of the spherical harmonic.
    orientation: Rotation3D, optional
        A rotation to apply to the pattern. If not provided, the
        identity rotation is used, i.e., the harmonic is evaluated in
        its canonical frame with no reorientation.
    condon_shortley_phase: bool, optional
        If True, includes the Condon-Shortley phase factor (-1)^m. Default is False.
    """

    def __init__(self, m, n, orientation=None, condon_shortley_phase: bool = False):
        self.m = m
        self.n = n
        self.condon_shortley_phase = condon_shortley_phase

        if orientation is None:
            orientation = Rotation3D(
                [0.0, 0.0, 0.0]
            )  # identity rotation, no-op default
        elif not isinstance(orientation, Rotation3D):
            raise TypeError(
                f"orientation must be a Rotation3D object, got {type(orientation).__name__}"
            )
        self._orientation = orientation

    def set_orientation(self, orientation):
        """
        Set orientation of directivity pattern.

        Parameters
        ----------
        orientation: Rotation3D
            New direction for the directivity pattern.
        """
        if not isinstance(orientation, Rotation3D):
            raise TypeError(
                f"orientation must be a Rotation3D object, got {type(orientation).__name__}"
            )
        self._orientation = orientation

    @property
    def is_impulse_response(self):
        return True

    @property
    def filter_len_ir(self):
        return 1

    def get_response_cartesian(self, directions, magnitude=False, frequency=None):
        local_dirs = self._orientation.rotate_transpose(directions.T)

        azimuth, colatitude, _ = cart2spher(local_dirs)

        return real_sph_harm(
            self.n,
            self.m,
            colatitude,
            azimuth,
            condon_shortley_phase=self.condon_shortley_phase,
        )[:, np.newaxis]

    def get_response(
        self, azimuth, colatitude=None, magnitude=False, frequency=None, degrees=True
    ):

        # world-frame cartesian unit vectors
        directions = spher2cart(azimuth, colatitude, degrees=degrees).T

        return self.get_response_cartesian(directions, magnitude=magnitude)

    def sample_rays(self, n_rays, rng=None):
        """Not yet implemented."""
        raise NotImplementedError
