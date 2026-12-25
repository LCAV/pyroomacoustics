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

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import scipy.special
from scipy import fft as sp_fft
from scipy.spatial.transform import Rotation

from ..doa import cart2spher, fibonacci_spherical_sampling, spher2cart
from .analytic import CardioidFamily, Omnidirectional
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


def _as_rotation_matrices(
    rotation: Union[np.ndarray, Rotation3D, Rotation],
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Normalize ``rotation`` to ``(B, 3, 3)`` float64 and return ``(mats, batch_shape)``."""
    if isinstance(rotation, Rotation3D):
        mat = np.asarray(rotation._rot_matrix, dtype=np.float64)
        return mat[None, :, :], ()
    if isinstance(rotation, Rotation):
        mat = np.asarray(rotation.as_matrix(), dtype=np.float64)
        if mat.ndim == 2:
            return mat[None, :, :], ()
        batch = mat.shape[:-2]
        return mat.reshape(-1, 3, 3), batch
    mat = np.asarray(rotation, dtype=np.float64)
    if mat.ndim < 2 or mat.shape[-2:] != (3, 3):
        raise ValueError(f"`rotation` must have shape (..., 3, 3) (got {mat.shape}).")
    if not np.all(np.isfinite(mat)):
        raise ValueError("`rotation` contains non-finite values.")
    batch = mat.shape[:-2]
    return mat.reshape(-1, 3, 3), batch


def _eval_acn_basis(order: int, directions: np.ndarray) -> np.ndarray:
    """
    Evaluate orthonormal real spherical harmonics (``condon_shortley_phase=False``)
    in ACN order up to ``order`` at Cartesian unit vectors ``directions`` of shape
    ``(Q, 3)``. Returns shape ``(Q, (order + 1) ** 2)``.
    """
    dirs = np.asarray(directions, dtype=np.float64)
    az, col, _ = cart2spher(dirs.T)
    all_m, all_n = get_mn_in_acn_order(order)
    q_pts = dirs.shape[0]
    k_tot = all_m.shape[0]
    n_grid = np.broadcast_to(all_n[None, :], (q_pts, k_tot))
    m_grid = np.broadcast_to(all_m[None, :], (q_pts, k_tot))
    return real_sph_harm(
        n_grid,
        m_grid,
        col[:, None],
        az[:, None],
        condon_shortley_phase=False,
    )


def real_sh_rotation_matrix(
    order: int,
    rotation: Union[np.ndarray, Rotation3D, Rotation],
) -> np.ndarray:
    r"""
    Compute the real Wigner-D rotation matrix :math:`D(R)` in ACN order up to
    spherical harmonic degree ``order`` using the Ivanic–Ruedenberg recurrence
    [Ivanic1996]_, [Ivanic1998]_.

    For any unit vector :math:`\mathbf{u} \in S^2` and proper rotation matrix
    :math:`R \in SO(3)`, the returned orthogonal block-diagonal matrix satisfies

    .. math::

        \mathbf{y}(R \mathbf{u}) = D(R) \, \mathbf{y}(\mathbf{u}),

    where :math:`\mathbf{y}(\mathbf{u})` is the ACN-ordered vector of real
    spherical harmonics :py:func:`real_sph_harm` (with
    ``condon_shortley_phase=False``).

    Note that the real Wigner-D blocks are identical for orthonormal, N3D, and
    SN3D Ambisonics normalizations because each normalization factor depends
    only on degree :math:`n`.

    Parameters
    ----------
    order : int
        Maximum spherical harmonic degree :math:`N \ge 0`.
    rotation : array_like, Rotation3D, or scipy.spatial.transform.Rotation
        Proper 3D rotation matrix of shape ``(3, 3)`` or batched
        ``(..., 3, 3)``, a :py:class:`Rotation3D`, or a
        :py:class:`scipy.spatial.transform.Rotation`.

    Returns
    -------
    D : numpy.ndarray, shape ``(..., (order + 1) ** 2, (order + 1) ** 2)``
        Orthogonal block-diagonal real spherical harmonic rotation matrix.

    References
    ----------
    .. [Ivanic1996] J. Ivanic and K. Ruedenberg, "Rotation Matrices for Real
       Spherical Harmonics. Direct Determination by Recursion," *J. Phys.
       Chem.*, vol. 100, no. 15, pp. 6342–6347, 1996.
    .. [Ivanic1998] J. Ivanic and K. Ruedenberg, "Additions and Corrections,"
       *J. Phys. Chem. A*, vol. 102, no. 45, pp. 9099–9100, 1998.
    """
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise TypeError(
            f"`order` must be an integer >= 0 (got {type(order).__name__})."
        )
    ord_int = int(order)
    if ord_int < 0:
        raise ValueError(f"`order` must be >= 0 (got {ord_int}).")

    mats, batch_shape = _as_rotation_matrices(rotation)
    n_batch = mats.shape[0]
    k_total = (ord_int + 1) ** 2
    out = np.zeros((n_batch, k_total, k_total), dtype=np.float64)
    out[:, 0, 0] = 1.0
    if ord_int == 0:
        return out.reshape(batch_shape + (1, 1))

    # l = 1 block: ACN (m = -1, 0, +1) corresponds to Cartesian (y, z, x).
    idx = [1, 2, 0]
    r1 = mats[:, idx, :][:, :, idx]  # (B, 3, 3)
    out[:, 1:4, 1:4] = r1

    r_prev = r1
    for ell in range(2, ord_int + 1):
        size = 2 * ell + 1
        r_curr = np.zeros((n_batch, size, size), dtype=np.float64)

        def _P(i: int, a: int, b: int) -> np.ndarray:
            ii = i + 1
            aa = a + (ell - 1)
            if b == ell:
                return (
                    r1[:, ii, 2] * r_prev[:, aa, 2 * ell - 2]
                    - r1[:, ii, 0] * r_prev[:, aa, 0]
                )
            if b == -ell:
                return (
                    r1[:, ii, 2] * r_prev[:, aa, 0]
                    + r1[:, ii, 0] * r_prev[:, aa, 2 * ell - 2]
                )
            return r1[:, ii, 1] * r_prev[:, aa, b + (ell - 1)]

        for m in range(-ell, ell + 1):
            abs_m = abs(m)
            delta = 1 if m == 0 else 0
            for mp in range(-ell, ell + 1):
                if abs(mp) == ell:
                    denom = float(2 * ell * (2 * ell - 1))
                else:
                    denom = float((ell + mp) * (ell - mp))

                val = np.zeros(n_batch, dtype=np.float64)

                # u * U
                u_num = (ell + m) * (ell - m)
                if u_num > 0:
                    u = math.sqrt(u_num / denom)
                    val += u * _P(0, m, mp)

                # v * V
                v_num = (1 + delta) * (ell + abs_m - 1) * (ell + abs_m)
                if v_num > 0:
                    v = 0.5 * math.sqrt(v_num / denom) * (1 - 2 * delta)
                    if m == 0:
                        V = _P(1, 1, mp) + _P(-1, -1, mp)
                    elif m > 0:
                        if m == 1:
                            V = math.sqrt(2.0) * _P(1, 0, mp)
                        else:
                            V = _P(1, m - 1, mp) - _P(-1, -(m - 1), mp)
                    else:
                        if m == -1:
                            V = math.sqrt(2.0) * _P(-1, 0, mp)
                        else:
                            V = _P(1, m + 1, mp) + _P(-1, -(m + 1), mp)
                    val += v * V

                # w * W
                if delta == 0:
                    w_num = (ell - abs_m - 1) * (ell - abs_m)
                    if w_num > 0:
                        w = -0.5 * math.sqrt(w_num / denom)
                        if m > 0:
                            W = _P(1, m + 1, mp) + _P(-1, -(m + 1), mp)
                        else:
                            W = _P(1, m - 1, mp) - _P(-1, -(m - 1), mp)
                        val += w * W

                r_curr[:, m + ell, mp + ell] = val

        start = ell * ell
        out[:, start : start + size, start : start + size] = r_curr
        r_prev = r_curr

    return out.reshape(batch_shape + (k_total, k_total))


@dataclass(frozen=True)
class AmbisonicsDecoder:
    """
    Immutable Ambisonics-to-channel decoder (analytical weights or MagLS FIR
    filterbank) for orthonormal ACN real spherical harmonics.

    Parameters
    ----------
    filters : numpy.ndarray, shape ``((order + 1) ** 2, L_dec)``, dtype float64
        Time-domain decoding filter per ACN channel. ``L_dec == 1`` for
        frequency-independent analytical directivities (omni, cardioid family,
        spherical harmonics); ``L_dec > 1`` for MagLS FIR decoders of
        impulse-response directivities such as SOFA HRTFs.
    order : int
        Ambisonics spherical harmonic order :math:`N`.
    modeling_delay : int
        Known integer sample delay baked into ``filters`` to ensure causality
        without circular wrap-around (``0`` when ``L_dec == 1``). When
        decoding a signal ``b_head`` of shape ``(K, T)``, trimming the first
        ``modeling_delay`` samples restores zero-latency alignment.
    cutoff_freq : float or None
        MagLS transition frequency in Hz (``None`` for frequency-independent
        decoders).
    fs : float or None
        Sampling frequency in Hz (``None`` for frequency-independent decoders).
    """

    filters: np.ndarray
    order: int
    modeling_delay: int = 0
    cutoff_freq: Optional[float] = None
    fs: Optional[float] = None

    @property
    def n_channels(self) -> int:
        return int(self.filters.shape[0])

    @property
    def filter_length(self) -> int:
        return int(self.filters.shape[1])

    def decode(self, sh_signals: np.ndarray, *, trim_delay: bool = True) -> np.ndarray:
        """
        Decode head-local ACN Ambisonics signals ``sh_signals`` of shape
        ``(K, n_samples)`` into a single 1D receiver channel waveform.
        """
        b = np.asarray(sh_signals, dtype=np.float64)
        if b.ndim != 2 or b.shape[0] != self.n_channels:
            raise ValueError(
                f"sh_signals must have shape ({self.n_channels}, n_samples) "
                f"(got {b.shape})."
            )
        n_samp = b.shape[1]
        if n_samp == 0:
            return np.zeros(0, dtype=np.float64)
        if self.filter_length == 1:
            return self.filters[:, 0] @ b

        n_conv = n_samp + self.filter_length - 1
        n_fft = sp_fft.next_fast_len(n_conv, real=True)
        B_f = sp_fft.rfft(b, n=n_fft, axis=-1)
        W_f = sp_fft.rfft(self.filters, n=n_fft, axis=-1)
        y = sp_fft.irfft(np.sum(B_f * W_f, axis=0), n=n_fft)[:n_conv]
        if trim_delay and self.modeling_delay > 0:
            return y[self.modeling_delay :]
        return y


def compute_magls_decoder(
    directivity: Optional[Directivity],
    order: int,
    fs: Optional[float] = None,
    *,
    cutoff_freq: Optional[float] = None,
    head_radius: float = 0.0875,
    c: float = 343.0,
    n_quad_points: Optional[int] = None,
    n_fft: Optional[int] = None,
    n_iters: int = 10,
    modeling_delay: Optional[int] = None,
    reg: float = 1e-6,
    diffuse_eq: bool = True,
) -> AmbisonicsDecoder:
    r"""
    Compute an orthonormal-ACN Ambisonics decoder for a receiver ``directivity``.

    - For ``None`` / :py:class:`Omnidirectional`, :py:class:`CardioidFamily`,
      and :py:class:`RealSphericalHarmonicsDirectivity`, returns the **exact**
      analytical 1-tap spherical-harmonic weights (zero approximation error).
    - For multi-tap impulse-response directivities (such as
      :py:class:`~pyroomacoustics.directivities.MeasuredDirectivity` / SOFA
      HRTFs), computes a **Magnitude Least-Squares (MagLS)** FIR decoder
      [Schorkhuber2018]_: complex least squares below ``cutoff_freq``
      (preserving interaural time differences and coherence) smoothly
      transitioning over one octave to iterative magnitude least squares above
      ``cutoff_freq`` (eliminating high-frequency spatial-aliasing roll-off and
      timbral coloration).
    - For arbitrary custom scalar :py:class:`Directivity` subclasses, projects
      the response onto order-``order`` real spherical harmonics over a uniform
      Fibonacci quadrature grid.

    Parameters
    ----------
    directivity : Directivity or None
        Receiver directivity in the transducer's body-local frame (any static
        orientation attached to ``directivity`` is included in the decoder).
    order : int
        Ambisonics order :math:`N \ge 0` (``(order + 1) ** 2`` ACN channels).
    fs : float, optional
        Sampling frequency in Hz. Required for impulse-response directivities
        with ``filter_len_ir > 1`` unless ``directivity.fs`` is set.
    cutoff_freq : float, optional
        MagLS crossover center frequency in Hz. Defaults to
        :math:`f_c = \max(1, N) c / (2 \pi r_{\mathrm{head}})`.
    head_radius : float, optional
        Effective head radius in meters used for the default ``cutoff_freq``
        (default: ``0.0875`` m).
    c : float, optional
        Speed of sound in m/s used for the default ``cutoff_freq`` (default:
        ``343.0`` m/s).
    n_quad_points : int, optional
        Number of uniform Fibonacci spherical quadrature points (default:
        ``max(240, 4 * (order + 2) ** 2)``).
    n_fft : int, optional
        FFT size for MagLS frequency-domain design (default: power of two
        ``>= max(512, 2 * filter_len_ir)``).
    n_iters : int, optional
        Number of alternating-projection MagLS phase-refinement iterations per
        frequency bin above the crossover (default: ``10``).
    modeling_delay : int, optional
        Causal modeling delay in samples baked into MagLS FIR filters (default:
        ``min(64, L_dec // 4)``).
    reg : float, optional
        Tikhonov regularization for spherical harmonic inversion (default:
        ``1e-6``).
    diffuse_eq : bool, optional
        If ``True`` (default), match the exact diffuse-field power spectrum
        above the crossover so high-frequency late reverberation retains true
        pinna/HRTF coloration without level loss.

    Returns
    -------
    AmbisonicsDecoder

    References
    ----------
    .. [Schorkhuber2018] C. Schörkhuber, M. Zaunschirm, and F. Zotter,
       "Binaural Rendering of Ambisonic Signals via Magnitude Least Squares,"
       *Proc. DAGA*, 2018.
    """
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise TypeError(
            f"`order` must be an integer >= 0 (got {type(order).__name__})."
        )
    ord_int = int(order)
    if ord_int < 0:
        raise ValueError(f"`order` must be >= 0 (got {ord_int}).")
    k_total = (ord_int + 1) ** 2

    # 1. Exact analytical path: None / Omnidirectional
    if directivity is None or isinstance(directivity, Omnidirectional):
        gain = 1.0 if directivity is None else float(directivity._gain)
        w = np.zeros((k_total, 1), dtype=np.float64)
        w[0, 0] = gain * math.sqrt(4.0 * math.pi)
        w.setflags(write=False)
        return AmbisonicsDecoder(filters=w, order=ord_int, modeling_delay=0)

    # 2. Exact analytical path: CardioidFamily (exact for order >= 1, order-0 omni part if order == 0)
    if isinstance(directivity, CardioidFamily):
        gain = float(directivity._gain)
        p = float(directivity._p)
        u_dir = np.asarray(directivity._orientation.unit_vector, dtype=np.float64)
        w = np.zeros((k_total, 1), dtype=np.float64)
        w[0, 0] = gain * p * math.sqrt(4.0 * math.pi)
        if ord_int >= 1:
            scale1 = gain * (1.0 - p) * math.sqrt(4.0 * math.pi / 3.0)
            w[1, 0] = scale1 * u_dir[1]  # m = -1 -> y
            w[2, 0] = scale1 * u_dir[2]  # m =  0 -> z
            w[3, 0] = scale1 * u_dir[0]  # m = +1 -> x
        w.setflags(write=False)
        return AmbisonicsDecoder(filters=w, order=ord_int, modeling_delay=0)

    # 3. Exact analytical path: RealSphericalHarmonicsDirectivity
    if isinstance(directivity, RealSphericalHarmonicsDirectivity):
        n_deg = int(directivity.n)
        m_ord = int(directivity.m)
        if n_deg > ord_int:
            raise ValueError(
                f"RealSphericalHarmonicsDirectivity(m={m_ord}, n={n_deg}) "
                f"requires Ambisonics order >= {n_deg} (got order={ord_int})."
            )
        # Body-frame SH evaluated at R_dir^T @ u equals row (n, m) of D(R_dir^T) @ y(u).
        d_mat = real_sh_rotation_matrix(ord_int, directivity._orientation._rot_matrix.T)
        acn_idx = n_deg * n_deg + n_deg + m_ord
        row = d_mat[acn_idx].copy()
        if directivity.condon_shortley_phase and m_ord != 0:
            # Match RealSphericalHarmonicsDirectivity's CS phase scaling in real_sph_harm.
            sign = -1.0 if (m_ord < 0 and (m_ord % 2) == 0) else 1.0
            row *= sign * ((-1.0) ** m_ord) / math.sqrt(2.0)
        w = np.ascontiguousarray(row[:, None], dtype=np.float64)
        w.setflags(write=False)
        return AmbisonicsDecoder(filters=w, order=ord_int, modeling_delay=0)

    # Uniform Fibonacci spherical quadrature grid for general / measured directivities.
    q_pts = (
        max(240, 4 * (ord_int + 2) ** 2)
        if n_quad_points is None
        else int(n_quad_points)
    )
    if q_pts < k_total:
        raise ValueError(f"n_quad_points={q_pts} must be >= (order + 1)^2 = {k_total}.")
    quad_dirs = np.ascontiguousarray(
        fibonacci_spherical_sampling(n_points=q_pts).T, dtype=np.float64
    )  # (Q, 3)
    Y = _eval_acn_basis(ord_int, quad_dirs)  # (Q, K)
    quad_w = (4.0 * math.pi) / float(q_pts)
    gram = quad_w * (Y.T @ Y) + float(reg) * np.eye(k_total, dtype=np.float64)
    Y_pinv = np.linalg.solve(gram, quad_w * Y.T)  # (K, Q)

    resp = np.asarray(directivity.get_response_cartesian(quad_dirs), dtype=np.float64)
    if resp.ndim == 1:
        resp = resp[:, None]
    if resp.shape[0] != q_pts:
        raise ValueError(
            f"{type(directivity).__name__}.get_response_cartesian returned shape "
            f"{resp.shape}, expected ({q_pts}, L)."
        )

    # 4. General scalar (1-tap) directivity: spherical harmonic LS projection
    if not directivity.is_impulse_response or resp.shape[1] == 1:
        w = np.ascontiguousarray(Y_pinv @ resp[:, :1], dtype=np.float64)
        w.setflags(write=False)
        return AmbisonicsDecoder(filters=w, order=ord_int, modeling_delay=0)

    # 5. Multi-tap IR directivity (e.g. MeasuredDirectivity / SOFA HRTF): MagLS FIR
    fs_val = fs if fs is not None else getattr(directivity, "fs", None)
    if fs_val is None or float(fs_val) <= 0.0:
        raise ValueError(
            "`fs` must be provided (or available on `directivity.fs`) for "
            "multi-tap impulse-response MagLS decoding."
        )
    fs_f = float(fs_val)
    ir_len = int(resp.shape[1])

    if cutoff_freq is None:
        fc = max(1, ord_int) * float(c) / (2.0 * math.pi * float(head_radius))
    else:
        fc = float(cutoff_freq)
        if not math.isfinite(fc) or fc < 0.0:
            raise ValueError(
                f"`cutoff_freq` must be finite and >= 0 (got {cutoff_freq})."
            )

    if modeling_delay is None:
        mod_delay = min(64, max(32, ir_len // 2))
    else:
        mod_delay = int(modeling_delay)
        if mod_delay < 0:
            raise ValueError(f"`modeling_delay` must be >= 0 (got {mod_delay}).")

    l_dec = max(256, 2 ** math.ceil(math.log2(max(2, ir_len + 2 * mod_delay + 32))))
    if n_fft is None:
        n_fft_val = max(512, 2 ** math.ceil(math.log2(max(2, 2 * l_dec))))
    else:
        n_fft_val = int(n_fft)
        if n_fft_val < l_dec:
            raise ValueError(
                f"`n_fft` ({n_fft_val}) must be >= decoder filter length ({l_dec})."
            )

    freqs = sp_fft.rfftfreq(n_fft_val, d=1.0 / fs_f)
    n_bins = freqs.shape[0]
    H = sp_fft.rfft(resp, n=n_fft_val, axis=-1)  # (Q, n_bins)

    # Estimate mean impulse peak delay so MagLS phase continuity preserves the
    # HRTF's natural group delay across the crossover without shifting to t = 0.
    mean_peak_samp = float(np.mean(np.argmax(np.abs(resp), axis=-1)))
    df = fs_f / float(n_fft_val)
    bin_phase_step = np.exp(-2j * math.pi * df * (mean_peak_samp / fs_f))

    H_mag = np.abs(H)  # (Q, n_bins)
    W_ls = Y_pinv @ H  # (K, n_bins)
    W_out = W_ls.copy()

    # Smooth 1-octave transition [fc / sqrt(2), fc * sqrt(2)] from LS to MagLS.
    f_lo = fc / math.sqrt(2.0)
    f_hi = fc * math.sqrt(2.0)
    n_it = max(1, int(n_iters))

    for b in range(n_bins):
        f_b = float(freqs[b])
        if f_b < f_lo:
            continue

        mag_target = H_mag[:, b]
        # Advance previous bin's decoded phase by the mean group-delay step.
        if b > 0:
            h_prev = (Y @ W_out[:, b - 1]) * bin_phase_step
            phase = np.angle(h_prev)
        else:
            phase = np.angle(H[:, b])

        w_mag = W_ls[:, b].copy()
        for _ in range(n_it):
            target = mag_target * np.exp(1j * phase)
            w_mag = Y_pinv @ target
            h_est = Y @ w_mag
            nz = np.abs(h_est) > 1e-15
            phase = np.where(nz, np.angle(h_est), phase)

        # Keep DC and Nyquist purely real.
        if b == 0 or (n_fft_val % 2 == 0 and b == n_bins - 1):
            w_mag = np.real(w_mag).astype(np.complex128)

        if diffuse_eq:
            true_pwr = float(np.mean(mag_target * mag_target))
            dec_pwr = float(np.sum(np.abs(w_mag) ** 2)) / (4.0 * math.pi)
            if true_pwr > 1e-24 and dec_pwr > 1e-24:
                w_mag = w_mag * math.sqrt(true_pwr / dec_pwr)

        if f_b >= f_hi or f_hi <= f_lo:
            W_out[:, b] = w_mag
        else:
            t_x = (math.log2(f_b) - math.log2(f_lo)) / (
                math.log2(f_hi) - math.log2(f_lo)
            )
            alpha = 0.5 * (1.0 - math.cos(math.pi * t_x))
            W_out[:, b] = (1.0 - alpha) * W_ls[:, b] + alpha * w_mag

    w_full = sp_fft.irfft(W_out, n=n_fft_val, axis=-1)
    if mod_delay > 0:
        w_full = np.roll(w_full, mod_delay, axis=-1)
    w_time = w_full[:, :l_dec].copy()
    # Gentle cosine taper at boundaries to prevent truncation clicks.
    taper_len = min(16, l_dec // 8)
    if taper_len >= 2:
        taper_hi = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, taper_len)))
        w_time[:, -taper_len:] *= taper_hi[None, :]
        if mod_delay >= taper_len:
            taper_lo = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, taper_len)))
            w_time[:, :taper_len] *= taper_lo[None, :]

    w_time = np.ascontiguousarray(w_time, dtype=np.float64)
    w_time.setflags(write=False)
    return AmbisonicsDecoder(
        filters=w_time,
        order=ord_int,
        modeling_delay=mod_delay,
        cutoff_freq=fc,
        fs=fs_f,
    )
