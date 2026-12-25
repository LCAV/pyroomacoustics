# Some classes to apply rotate objects or indicate directions in 3D space.
# Copyright (C) 2022-2024  Prerak Srivastava, Robin Scheibler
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
Source and microphone directivities can be measured in an anechoic chamber.
Such measurements result in a collection of impulse responses or transfer functions,
each associated with a specific source and receiver (i.e., microphone) direction.
The `SOFA file format <https://www.sofaconventions.org>`_ is a standard format
for storing such directional measurements (including HRTFs and loudspeaker
directivities).

This sub-module reads measurements from SOFA files so they can be used directly
in room acoustics simulations.

The workhorse of this module is :py:class:`MeasuredDirectivityFile`, which
loads a SOFA file and standardizes its coordinates and sampling rate. A single
SOFA file can contain multiple transducers (for example, the left and right
ears of a dummy head). Individual patterns are extracted as
:py:class:`MeasuredDirectivity` objects via
:py:meth:`MeasuredDirectivityFile.get_mic_directivity` or
:py:meth:`MeasuredDirectivityFile.get_source_directivity` and attached to
:py:class:`~pyroomacoustics.simulation.transducers.Microphone` or
:py:class:`~pyroomacoustics.simulation.transducers.Source` instances.

Because measurements are only sampled at discrete angles on the sphere:

* In **static simulations** (:py:func:`~pyroomacoustics.simulation.simulator.compute_rir`),
  the closest measured direction is looked up for each reflection path. To
  obtain a denser, more uniform angular grid, :py:class:`MeasuredDirectivityFile`
  supports spherical harmonics interpolation via ``interp_order`` (e.g.,
  ``interp_order=12``) and ``interp_n_points``.
* In **dynamic simulations** (:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`),
  :py:class:`MeasuredDirectivity` automatically performs smooth spherical
  interpolation with separated minimum-phase responses and fractional onset
  delays (ITD), so pre-resampling with ``interp_order`` is normally not needed.

Here is an example of loading a dummy-head HRTF and constructing a co-located
binaural receiver:

.. code-block:: python

    import pyroomacoustics as pra
    from pyroomacoustics.directivities import MeasuredDirectivityFile, Rotation3D

    fs = 16000

    # Load a SOFA file from the built-in database (or a local path)
    hrtf = MeasuredDirectivityFile(
        path="mit_kemar_normal_pinna.sofa",
        fs=fs,
        interp_order=12,
        interp_n_points=1000,
    )

    # Rotate the head by 30 degrees around the vertical (+z) axis
    orientation = Rotation3D([30.0], "z", degrees=True)

    # Extract left and right ear directivities and combine on one co-located Microphone
    dir_left = hrtf.get_mic_directivity("left", orientation=orientation)
    dir_right = hrtf.get_mic_directivity("right", orientation=orientation)
    binaural_head = pra.Microphone(
        [2.5, 3.0, 1.5],
        directivity=[dir_left, dir_right],
        name="kemar_head",
    )
"""

import math
import threading
from pathlib import Path

import numpy as np
from scipy import fft as sp_fft
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull, QhullError, SphericalVoronoi, cKDTree

from .. import random
from ..acoustics import AntoniOctaveFilterBank
from ..datasets import SOFADatabase
from ..directivities.integration import spherical_integral
from ..doa import Grid, GridSphere, cart2spher, fibonacci_spherical_sampling, spher2cart
from ..parameters import constants
from ..utilities import requires_matplotlib
from .base import Directivity
from .direction import Rotation3D
from .integration import robust_spherical_voronoi_areas
from .interp import spherical_interpolation
from .sofa import open_sofa_file


class _SharedLock:
    """Pickleable lock wrapper preserving shared lock identity across siblings."""

    def __init__(self):
        self._lock = threading.Lock()

    def __enter__(self):
        return self._lock.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._lock.__exit__(exc_type, exc_val, exc_tb)

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self._lock = threading.Lock()


def _build_spherical_triangulation(local_dirs: np.ndarray):
    """
    Build a spherical Delaunay triangulation on S^2 via 3D ConvexHull with
    precomputed 3x3 inverse vertex matrices and centroid KD-tree for fast
    barycentric lookup. Rejects back-closing chordal facets on partial
    hemispheres/caps and returns ``None`` for degenerate / coplanar grids.
    """
    pts = np.asarray(local_dirs, dtype=np.float64)
    n_pts = pts.shape[0]
    if n_pts < 4:
        return None
    norms = np.linalg.norm(pts, axis=-1, keepdims=True)
    if np.any(norms <= 1e-12):
        return None
    pts_u = pts / norms
    _, uniq_idx = np.unique(np.round(pts_u, 5), axis=0, return_index=True)
    uniq_pts = pts_u[uniq_idx]
    if uniq_pts.shape[0] < 4:
        return None
    try:
        hull = ConvexHull(pts_u)
    except (QhullError, ValueError):
        return None

    simplices_raw = np.asarray(hull.simplices, dtype=np.int32)
    verts = pts_u[simplices_raw]  # (T, 3, 3)
    dets = np.linalg.det(verts)
    offsets = hull.equations[:, 3]
    # Compute each vertex's nearest distinct neighbor angle on S^2 (ignoring
    # repeated pole entries) so hole-closing chordal facets on partial grids
    # (e.g., MIT KEMAR el >= -40 deg, CIPIC, ARI) can be rejected cleanly via
    # their empty circumcap radius arccos(-offset).
    k_nn_u = min(4, uniq_pts.shape[0])
    d_q, _ = cKDTree(uniq_pts).query(pts_u, k=k_nn_u)
    if d_q.ndim == 1:
        d_q = d_q[:, None]
    d_distinct = np.where(d_q > 1e-5, d_q, np.inf)
    nn_chord = np.min(d_distinct, axis=-1)
    nn_chord = np.where(np.isfinite(nn_chord), nn_chord, d_q[:, -1])
    nn_angle = 2.0 * np.arcsin(np.clip(0.5 * nn_chord, 0.0, 1.0))
    local_nn = np.max(nn_angle[simplices_raw], axis=-1)
    cap_radius = np.arccos(np.clip(-offsets, -1.0, 1.0))
    max_cap = np.maximum(3.0 * local_nn, math.radians(10.0))

    # True outward spherical Delaunay facets have the origin strictly on the
    # interior (negative) side of the facet hyperplane (offset < 0, rejecting
    # back-closing rim facets on sub-hemisphere caps) and an empty circumcap
    # consistent with local grid spacing (rejecting bottom/polar hole chords).
    valid = (np.abs(dets) > 1e-10) & (offsets < -1e-7) & (cap_radius <= max_cap)
    if not np.any(valid):
        return None

    simplices = np.ascontiguousarray(simplices_raw[valid], dtype=np.int32)
    m_inv = np.ascontiguousarray(np.linalg.inv(verts[valid]), dtype=np.float64)
    centroids = np.sum(verts[valid], axis=1)
    c_norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
    valid_c = c_norms[:, 0] > 1e-12
    if not np.all(valid_c):
        simplices = np.ascontiguousarray(simplices[valid_c], dtype=np.int32)
        m_inv = np.ascontiguousarray(m_inv[valid_c], dtype=np.float64)
        centroids = centroids[valid_c]
        c_norms = c_norms[valid_c]
    if simplices.shape[0] == 0:
        return None

    centroids_u = np.ascontiguousarray(centroids / c_norms, dtype=np.float64)
    simplices.setflags(write=False)
    m_inv.setflags(write=False)
    centroids_u.setflags(write=False)
    return {
        "simplices": simplices,
        "M_inv": m_inv,
        "centroid_tree": cKDTree(centroids_u),
    }


def _query_spherical_barycentric(
    local_query_dirs: np.ndarray,
    local_pts: np.ndarray,
    local_kdtree: cKDTree,
    tri,
):
    """
    Compute spherical barycentric vertex indices ``(Q, 3)`` and non-negative
    weights ``(Q, 3)`` summing to 1 for unit query directions ``(Q, 3)``.
    Falls back cleanly to k-NN inverse-distance weighting on partial/degenerate
    grids.
    """
    u = np.asarray(local_query_dirs, dtype=np.float64)
    n_q = u.shape[0]
    n_pts = local_pts.shape[0]
    verts_out = np.zeros((n_q, 3), dtype=np.int32)
    weights_out = np.zeros((n_q, 3), dtype=np.float64)
    if n_q == 0:
        return verts_out, weights_out

    unmatched = np.ones(n_q, dtype=bool)
    if tri is not None:
        simplices = tri["simplices"]
        m_inv = tri["M_inv"]
        k_cand = min(32, simplices.shape[0])
        _, cand = tri["centroid_tree"].query(u, k=k_cand)
        if cand.ndim == 1:
            cand = cand[:, None]
        # Solve w @ V = u => w = u @ inv(V), then normalize by sum(w) before
        # thresholding and scoring so shallow chordal facets cannot outscore true faces.
        w_all = np.einsum("qi,qkij->qkj", u, m_inv[cand])
        w_sum = np.sum(w_all, axis=-1)
        w_norm = w_all / np.where(w_sum > 1e-6, w_sum, 1.0)[..., None]
        w_min = np.min(w_norm, axis=-1)
        ok = (w_min >= -1e-5) & (w_sum > 1e-6)
        has_ok = np.any(ok, axis=-1)
        if np.any(has_ok):
            scores = np.where(ok, w_min, -np.inf)
            best_c = np.argmax(scores[has_ok], axis=-1)
            q_ok = np.flatnonzero(has_ok)
            face_idx = cand[q_ok, best_c]
            w_sel = np.maximum(w_norm[q_ok, best_c], 0.0)
            w_sel /= np.sum(w_sel, axis=-1, keepdims=True)
            verts_out[q_ok] = simplices[face_idx]
            weights_out[q_ok] = w_sel
            unmatched[q_ok] = False

    if np.any(unmatched):
        q_fb = np.flatnonzero(unmatched)
        k_nn = min(3, n_pts)
        dists, idxs = local_kdtree.query(u[q_fb], k=k_nn)
        if k_nn == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        for i_loc, q_idx in enumerate(q_fb):
            d_row = dists[i_loc]
            idx_row = idxs[i_loc]
            if d_row[0] < 1e-9 or k_nn == 1:
                verts_out[q_idx] = int(idx_row[0])
                weights_out[q_idx, 0] = 1.0
            else:
                inv_d = 1.0 / np.maximum(d_row, 1e-12)
                inv_d /= np.sum(inv_d)
                verts_out[q_idx, :k_nn] = idx_row
                weights_out[q_idx, :k_nn] = inv_d
                if k_nn < 3:
                    verts_out[q_idx, k_nn:] = int(idx_row[0])

    return verts_out, weights_out


def _decompose_min_phase_and_onset(irs: np.ndarray, fs: float):
    """
    Decompose a bank of measured impulse responses ``(N, L)`` into:

    - ``h_min``: real-cepstrum minimum-phase filters ``(N, L)`` preserving exact
      magnitude spectra and polarity, with a gentle tail taper.
    - ``onset_delays``: smooth fractional onset delays ``(N,)`` in samples
      estimated via low-pass cross-correlation between ``irs`` and ``h_min``
      with parabolic peak interpolation.
    """
    h = np.asarray(irs, dtype=np.float64)
    n_grid, ir_len = h.shape
    if n_grid == 0 or ir_len == 0:
        h_empty = np.zeros((n_grid, ir_len), dtype=np.float64)
        tau_empty = np.zeros(n_grid, dtype=np.float64)
        nz_empty = np.zeros(n_grid, dtype=bool)
        h_empty.setflags(write=False)
        tau_empty.setflags(write=False)
        nz_empty.setflags(write=False)
        return h_empty, tau_empty, nz_empty

    if ir_len == 1:
        h_out = np.array(h, dtype=np.float64, copy=True)
        tau_out = np.zeros(n_grid, dtype=np.float64)
        nz_out = np.abs(h_out[:, 0]) > 1e-15
        h_out.setflags(write=False)
        tau_out.setflags(write=False)
        nz_out.setflags(write=False)
        return h_out, tau_out, nz_out

    n_fft = 1 << int(math.ceil(math.log2(max(4 * ir_len, 512))))
    H = sp_fft.rfft(h, n=n_fft, axis=-1)
    mag = np.abs(H)
    peak_mag = np.max(mag, axis=-1, keepdims=True)
    is_zero = peak_mag[:, 0] <= 1e-15

    # Soft per-IR log-magnitude floor avoids -inf at spectral notches.
    mag_floor = np.maximum(1e-8 * peak_mag, 1e-15)
    log_mag = np.log(np.maximum(mag, mag_floor))
    ceps = sp_fft.irfft(log_mag, n=n_fft, axis=-1)

    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    H_min = np.exp(sp_fft.rfft(ceps * win[None, :], n=n_fft, axis=-1))
    h_min = sp_fft.irfft(H_min, n=n_fft, axis=-1)[:, :ir_len].copy()

    # Gentle half-cosine tail taper on the final few samples prevents truncation clicks.
    n_taper = min(8, ir_len // 8)
    if n_taper >= 2:
        taper = 0.5 * (
            1.0 + np.cos(math.pi * np.arange(1, n_taper + 1) / float(n_taper + 1))
        )
        h_min[:, -n_taper:] *= taper[None, :]

    # Smooth low-pass cross-correlation R[tau] = IRFFT(W_LP * H * conj(H_min))
    # extracts fractional excess onset delay (ITD) immune to HF pinna notches.
    freqs = sp_fft.rfftfreq(n_fft, d=1.0 / float(fs))
    f_cut = min(3000.0, 0.35 * float(fs))
    lp = np.where(freqs <= f_cut, 0.5 * (1.0 + np.cos(math.pi * freqs / f_cut)), 0.0)
    mag_sq = mag * mag
    total_spec_e = np.sum(mag_sq, axis=-1)
    lp_spec_e = np.sum(mag_sq * lp[None, :], axis=-1)
    lp_weight_sum = max(float(np.sum(lp)), 1e-12)
    # Sample-rate-invariant ratio of mean PSD in the low-pass band vs full band
    # (1.0 for a flat-spectrum impulse at any fs; << 1 for >3 kHz high-pass IRs).
    lp_psd_ratio = (lp_spec_e / lp_weight_sum) / np.maximum(
        total_spec_e / float(freqs.shape[0]), 1e-30
    )
    xcorr = sp_fft.irfft(lp[None, :] * H * np.conj(H_min), n=n_fft, axis=-1)

    onset_delays = np.zeros(n_grid, dtype=np.float64)
    for i in range(n_grid):
        if is_zero[i]:
            h_min[i] = 0.0
            continue
        # Fallback to 4x-oversampled broadband cross-correlation for high-pass /
        # >3 kHz IRs whose low-pass mean PSD is < 15% of the broadband mean PSD.
        # Oversampling prevents high-frequency negative sidelobes from beating a
        # half-sample-straddling mainlobe peak; Nyquist bin is halved for exact
        # zero-padded real IFFT scaling.
        if lp_psd_ratio[i] < 0.15:
            os_factor = 4
            n_xc = os_factor * n_fft
            spec_bb = np.zeros(n_xc // 2 + 1, dtype=np.complex128)
            spec_bb[: H.shape[1]] = H[i] * np.conj(H_min[i])
            spec_bb[n_fft // 2] *= 0.5
            xc_os = sp_fft.irfft(spec_bb, n=n_xc)
            k0_os = int(np.argmax(np.abs(xc_os[: ir_len * os_factor])))
            y0 = float(xc_os[k0_os])
            if y0 < 0.0:
                h_min[i] = -h_min[i]
                ym = -float(xc_os[(k0_os - 1) % n_xc])
                y0 = -y0
                yp = -float(xc_os[(k0_os + 1) % n_xc])
            else:
                ym = float(xc_os[(k0_os - 1) % n_xc])
                yp = float(xc_os[(k0_os + 1) % n_xc])
            denom = ym - 2.0 * y0 + yp
            delta = (
                float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
                if denom < -1e-18
                else 0.0
            )
            onset_delays[i] = max(0.0, (float(k0_os) + delta) / float(os_factor))
            continue

        xc = xcorr[i]
        k0 = int(np.argmax(np.abs(xc[:ir_len])))
        y0 = float(xc[k0])
        if y0 < 0.0:
            # Preserve inverted polarity (e.g. negative lobes / inverted mics).
            h_min[i] = -h_min[i]
            ym = -float(xc[(k0 - 1) % n_fft])
            y0 = -y0
            yp = -float(xc[(k0 + 1) % n_fft])
        else:
            ym = float(xc[(k0 - 1) % n_fft])
            yp = float(xc[(k0 + 1) % n_fft])
        # Require strictly concave local maximum (denom < 0) before parabolic step.
        denom = ym - 2.0 * y0 + yp
        if denom < -1e-18:
            delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
        else:
            delta = 0.0
        onset_delays[i] = max(0.0, float(k0) + delta)

    is_nonzero = np.ascontiguousarray(~is_zero, dtype=bool)
    h_min.setflags(write=False)
    onset_delays.setflags(write=False)
    is_nonzero.setflags(write=False)
    return h_min, onset_delays, is_nonzero


class MeasuredDirectivityEnergyDistribution(random.distributions.Distribution):
    """
    This object draws samples from the distribution defined by the energy
    of the measured directional response object.

    Parameters
    ----------
    kdtree: array_like
        A kd-tree for the measurement points in cartesian coordinates.
    energy: array_like
        The energy measured at each measurement point.
    areas: array_like
        The areas of the spherical voronoi of the kd-tree.
        If not provided, they are computed.
    orientation: Rotation3D, optional
        If provided, ``kdtree`` is assumed to be in the local (unrotated) frame
        and world-frame query vectors are rotated into the local frame via
        ``orientation`` before querying ``kdtree``.
    """

    def __init__(self, kdtree, energy, areas=None, orientation=None):
        super().__init__(kdtree.m)
        self._kdtree = kdtree
        self._orientation = orientation
        self._energy = energy / energy.max()

        self._sampler = random.sampler.RejectionSampler(
            desired_func=self._pattern,
            proposal_dist=random.distributions.UnnormalizedUniformSpherical(self.dim),
            scale=1.0,
        )

        # The normalizing constant of the pdf is computed by spherical integration.
        if areas is None:
            areas = robust_spherical_voronoi_areas(kdtree.data)
        self._normalizing_constant = np.sum(areas * self._energy)

    def _pattern(self, x):
        if self._orientation is not None:
            x = np.asarray(x, dtype=np.float64) @ self._orientation._rot_matrix
        _, index = self._kdtree.query(x)
        return self._energy[index]

    def pdf(self, x):
        return self._pattern(x) / self._normalizing_constant

    def sample(self, size=None, rng=None):
        return self._sampler(size=size, rng=rng)


class MeasuredDirectivity(Directivity):
    """
    A class to store directivity patterns obtained by measurements.

    The underlying spherical KD-tree is built in the unrotated local frame and
    can be shared across rotated orientations of the same measurement grid;
    query directions are rotated into the local frame on lookup.

    Parameters
    ----------
    orientation: Rotation3D
        A rotation to apply to the pattern
    grid: doa.Grid
        The grid of unit vectors where the measurements were taken
    impulse_responses: np.ndarray, (n_grid, n_ir)
        The impulse responses corresponding to the grid points
    fs: int
        The sampling frequency of the impulse responses
    """

    def __init__(
        self,
        orientation,
        grid,
        impulse_responses,
        fs,
        *,
        _local_kdtree=None,
        _areas_cache=None,
        _band_energy_cache=None,
        _triangulation_cache=None,
        _min_phase_cache=None,
        _cache_lock=None,
    ):
        if not isinstance(orientation, Rotation3D):
            raise ValueError("Orientation must be a Rotation3D object")

        if not isinstance(grid, Grid):
            raise ValueError("Grid must be a Grid object")

        self._original_grid = grid
        self._local_dirs = np.ascontiguousarray(grid.cartesian.T, dtype=np.float64)
        self._irs = impulse_responses
        self.fs = fs

        # Share head-local KD-tree and caches across rotated orientations
        # (including directly-constructed instances cloned via `with_orientation`).
        self._local_kdtree = (
            _local_kdtree if _local_kdtree is not None else cKDTree(self._local_dirs)
        )
        self._areas_cache = _areas_cache if _areas_cache is not None else {}
        self._band_energy_cache = (
            _band_energy_cache if _band_energy_cache is not None else {}
        )
        self._triangulation_cache = (
            _triangulation_cache if _triangulation_cache is not None else {}
        )
        self._min_phase_cache = _min_phase_cache if _min_phase_cache is not None else {}
        self._cache_lock = _cache_lock if _cache_lock is not None else _SharedLock()
        self._band_energies = None
        self._triangulation = None
        self._min_phase_data = None

        self._orientation = orientation
        self._grid_cache = None
        self._kdtree_cache = None
        self._energy_distribution_cache = None

    def with_orientation(self, orientation):
        """
        Return a lightweight :py:class:`MeasuredDirectivity` sharing all
        head-local grids, KD-trees, and min-phase caches with a new
        :py:class:`Rotation3D`.
        """
        return MeasuredDirectivity(
            orientation,
            self._original_grid,
            self._irs,
            self.fs,
            _local_kdtree=self._local_kdtree,
            _areas_cache=self._areas_cache,
            _band_energy_cache=self._band_energy_cache,
            _triangulation_cache=self._triangulation_cache,
            _min_phase_cache=self._min_phase_cache,
            _cache_lock=self._cache_lock,
        )

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._cache_lock is None:
            self._cache_lock = _SharedLock()

    @property
    def is_impulse_response(self):
        return True

    @property
    def filter_len_ir(self):
        """Length of the impulse response in samples"""
        return self._irs.shape[-1]

    @property
    def n_directions(self):
        """Number of measured directions in the underlying grid."""
        return int(self._local_dirs.shape[0])

    @property
    def _grid(self):
        if self._grid_cache is None:
            self._grid_cache = GridSphere(
                cartesian_points=self._orientation.rotate(self._original_grid.cartesian)
            )
        return self._grid_cache

    @property
    def _kdtree(self):
        if self._kdtree_cache is None:
            self._kdtree_cache = cKDTree(self.get_direction_vectors())
        return self._kdtree_cache

    def get_direction_vectors(self):
        """
        Get the direction vectors of the measurements.

        Returns
        -------
        A (n_directions, 3) numpy ndarray of unit vectors.
        """
        return self._local_dirs @ self._orientation._rot_matrix.T

    def _query_world_directions(self, directions):
        """Rotate world-frame Cartesian directions into local frame and query KD-tree."""
        dirs = np.asarray(directions, dtype=np.float64)
        local_dirs = dirs @ self._orientation._rot_matrix
        _, index = self._local_kdtree.query(local_dirs)
        return index

    def _compute_band_energies(self, octave_bands=None):
        # Use an energy preserving octave band filterbank to compute the per
        # band energy of the impulse responses (computed lazily on demand,
        # e.g. for source ray sampling, and cached per SOFA measurement and
        # filterbank configuration).
        if octave_bands is None:
            base_freq = constants.get("octave_bands_base_freq")
            n_fft = constants.get("octave_bands_n_fft")
            cache_key = ("default", float(base_freq), int(n_fft))
        else:
            if not math.isclose(
                float(octave_bands.fs), float(self.fs), rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"MeasuredDirectivity sampling rate ({self.fs} Hz) does not "
                    f"match octave_bands sampling rate ({octave_bands.fs} Hz)."
                )
            cache_key = (
                type(octave_bands).__name__,
                float(octave_bands.base_freq),
                int(octave_bands.n_fft),
                int(octave_bands.n_bands),
                bool(getattr(octave_bands, "third", False)),
                float(getattr(octave_bands, "overlap_ratio", 0.5)),
                int(getattr(octave_bands, "slope", 0)),
                tuple(float(c) for c in octave_bands.centers),
            )

        with self._cache_lock:
            if (
                self._band_energies is not None
                and self._band_energies["cache_key"] == cache_key
            ):
                return self._band_energies

            if (
                self._band_energy_cache is not None
                and cache_key in self._band_energy_cache
            ):
                data = self._band_energy_cache[cache_key]
                self._band_energies = data
                return data

            if octave_bands is None:
                fb = AntoniOctaveFilterBank(
                    base_frequency=base_freq,
                    fs=self.fs,
                    n_fft=n_fft,
                )
            else:
                fb = octave_bands

            bw = np.asarray(fb.get_bw(), dtype=np.float64)
            if np.any(bw <= 0.0):
                raise ValueError(
                    "Octave filterbank has one or more zero-bandwidth bands "
                    f"(fs={fb.fs} Hz, n_fft={fb.n_fft}, n_bands={fb.n_bands}). "
                    "Increase octave_bands_n_fft."
                )

            # Energies per direction and octave band, shape == (n_grid, n_bands).
            # Normalized per bandwidth and area.
            if self._areas_cache is not None and "areas" in self._areas_cache:
                areas = self._areas_cache["areas"]
            else:
                areas = np.asarray(
                    robust_spherical_voronoi_areas(self._local_dirs), dtype=np.float64
                ).copy()
                areas.setflags(write=False)
                if self._areas_cache is not None:
                    self._areas_cache["areas"] = areas

            norm = bw / np.sum(bw)
            energies = np.asarray(fb.energy(self._irs) / norm, dtype=np.float64)

            # The total energy per direction over all bands.
            energy_per_direction = energies.sum(axis=-1)

            # We need to normalize by the total band energy because the rays are drawn
            # over all the bands together.
            total_energy = float(np.sum(energies * areas[:, None]))

            # Ray energies to use with the deterministic sampler.
            energies_coeff_deterministic = energies

            # Ray energies to use with the random sampler.
            e_norm = (energy_per_direction / total_energy)[:, None]
            energies_coeff_random = energies / e_norm

            for arr in (
                energies,
                energy_per_direction,
                energies_coeff_random,
            ):
                arr.setflags(write=False)

            data = {
                "cache_key": cache_key,
                "areas": areas,
                "energies": energies,
                "energy_per_direction": energy_per_direction,
                "total_energy": total_energy,
                "energies_coeff_deterministic": energies_coeff_deterministic,
                "energies_coeff_random": energies_coeff_random,
            }
            self._band_energies = data
            if self._band_energy_cache is not None:
                self._band_energy_cache[cache_key] = data
            return data

    @property
    def areas(self):
        return self._compute_band_energies()["areas"]

    @property
    def energies(self):
        return self._compute_band_energies()["energies"]

    @property
    def energy_per_direction(self):
        return self._compute_band_energies()["energy_per_direction"]

    @property
    def total_energy(self):
        return self._compute_band_energies()["total_energy"]

    @property
    def energies_coeff_deterministic(self):
        return self._compute_band_energies()["energies_coeff_deterministic"]

    @property
    def energies_coeff_random(self):
        return self._compute_band_energies()["energies_coeff_random"]

    def _get_energy_distribution(self, octave_bands=None):
        data = self._compute_band_energies(octave_bands=octave_bands)
        cache_key = data["cache_key"]
        with self._cache_lock:
            cache = self._energy_distribution_cache
            if not isinstance(cache, dict):
                cache = {}
                self._energy_distribution_cache = cache
            dist = cache.get(cache_key)
            if dist is None:
                dist = MeasuredDirectivityEnergyDistribution(
                    self._local_kdtree,
                    data["energy_per_direction"],
                    areas=data["areas"],
                    orientation=self._orientation,
                )
                cache[cache_key] = dist
            return dist

    @property
    def energy_distribution(self):
        return self._get_energy_distribution()

    def set_orientation(self, orientation):
        """
        Set orientation of directivity pattern.

        Parameters
        ----------
        orientation : Rotation3D
            New direction for the directivity pattern.
        """
        if not isinstance(orientation, Rotation3D):
            raise ValueError("Orientation must be a Rotation3D object")

        self._orientation = orientation
        self._grid_cache = None
        self._kdtree_cache = None
        self._energy_distribution_cache = None

    def _get_min_phase_decomposition(self):
        """
        Lazily compute and cache the head-local spherical triangulation,
        minimum-phase filter bank ``h_min``, and smooth fractional onset delays
        ``onset_delays`` (in samples).
        """
        if self._min_phase_data is not None and self._triangulation is not None:
            return self._min_phase_data, self._triangulation

        with self._cache_lock:
            if self._triangulation is None:
                if (
                    self._triangulation_cache is not None
                    and "tri" in self._triangulation_cache
                ):
                    self._triangulation = self._triangulation_cache["tri"]
                else:
                    tri = _build_spherical_triangulation(self._local_dirs)
                    # Wrap in a 1-tuple so cached `None` (coplanar grid) is distinguishable from uncomputed.
                    self._triangulation = (tri,)
                    if self._triangulation_cache is not None:
                        self._triangulation_cache["tri"] = self._triangulation

            if self._min_phase_data is None:
                if (
                    self._min_phase_cache is not None
                    and "data" in self._min_phase_cache
                ):
                    self._min_phase_data = self._min_phase_cache["data"]
                else:
                    h_min, onset_delays, is_nonzero = _decompose_min_phase_and_onset(
                        self._irs, self.fs
                    )
                    self._min_phase_data = (h_min, onset_delays, is_nonzero)
                    if self._min_phase_cache is not None:
                        self._min_phase_cache["data"] = self._min_phase_data

            return self._min_phase_data, self._triangulation

    def get_min_phase_interpolation(self, directions):
        """
        Compute spherical barycentric interpolation weights and smoothly
        interpolated fractional onset delays (in samples) for Cartesian query
        directions ``directions`` of shape ``(N, 3)`` in the directivity's
        world frame.

        Returns
        -------
        h_min : ndarray, shape (n_grid, filter_len_ir), float64
            Shared read-only minimum-phase impulse response table.
        vertices : ndarray, shape (N, 3), int32
            Indices into ``h_min`` for each query direction.
        weights : ndarray, shape (N, 3), float64
            Non-negative barycentric weights summing to 1.
        onset_delays : ndarray, shape (N,), float64
            Interpolated fractional onset delays in samples.
        """
        (h_min, onset_delays, is_nonzero), (tri,) = self._get_min_phase_decomposition()
        dirs = np.asarray(directions, dtype=np.float64)
        if dirs.ndim != 2 or dirs.shape[1] != 3:
            raise ValueError(
                f"`directions` must have shape (N, 3) (got shape {dirs.shape})."
            )
        local_dirs = dirs @ self._orientation._rot_matrix
        norms = np.linalg.norm(local_dirs, axis=-1, keepdims=True)
        safe = norms > 1e-12
        local_u = np.where(
            safe, local_dirs / np.where(safe, norms, 1.0), np.array([1.0, 0.0, 0.0])
        )
        verts, weights = _query_spherical_barycentric(
            local_u, self._local_dirs, self._local_kdtree, tri
        )
        # Exclude exact-zero null vertices from onset-delay interpolation so
        # rotating past a null does not pull the VDL delay toward 0.
        nz_w = weights * is_nonzero[verts]
        nz_sum = np.sum(nz_w, axis=-1, keepdims=True)
        eff_w = np.where(
            nz_sum > 1e-12, nz_w / np.where(nz_sum > 1e-12, nz_sum, 1.0), weights
        )
        interp_delays = np.sum(eff_w * onset_delays[verts], axis=-1)
        return h_min, verts, weights, interp_delays

    def get_response_cartesian(self, directions, magnitude=False):
        """
        Get response for provided direction cartesian vectors.

        Parameters
        ----------
        cartesian: np.ndarray, (n_points, 3)
            The direction of the desired responses
        magnitude: bool
            Ignored

        Returns
        -------
        resp : :py:class:`~numpy.ndarray`
            Response at provided directions.
        """
        index = self._query_world_directions(directions)
        return self._irs[index, :]

    def get_response(self, azimuth, colatitude=None, magnitude=False, degrees=True):
        """
        Get response for provided angles.

        Parameters
        ----------
        azimuth: np.ndarray, (n_points,)
            The azimuth of the desired responses
        colatitude: np.ndarray, (n_points,)
            The colatitude of the desired responses
        magnitude: bool
            Ignored
        degrees: bool
            If ``True``, indicates that azimuth and colatitude are provided in degrees
        """
        if degrees:
            azimuth = np.radians(azimuth)
            colatitude = np.radians(colatitude)

        cart = spher2cart(azimuth, colatitude)

        return self.get_response_cartesian(cart.T)

    def sample_rays(self, n_rays, rng=None, octave_bands=None):
        """
        Sample ray directions and per-band energies for ray tracing.

        Parameters
        ----------
        n_rays : int
            Number of rays to sample.
        rng : numpy.random.Generator or None, optional
            Random generator for stochastic sampling. When ``None`` (default),
            deterministic Fibonacci spherical sampling is used.
        octave_bands : BaseOctaveFilterBank or None, optional
            Octave or fractional-octave filterbank used to compute per-band
            energies. When provided (e.g., by
            :py:class:`~pyroomacoustics.simulation.simulator.Simulator`),
            global ``pyroomacoustics.constants`` are not read and band energies
            match the simulator's filterbank (including 1/3-octave bands).
        """
        data = self._compute_band_energies(octave_bands=octave_bands)
        if rng is None:
            rays = fibonacci_spherical_sampling(n_points=n_rays).T
            energies_coeff = data["energies_coeff_deterministic"]
        else:
            dist = self._get_energy_distribution(octave_bands=octave_bands)
            rays = dist.sample(size=n_rays, rng=rng)
            energies_coeff = data["energies_coeff_random"] / (4.0 * np.pi)

        index = self._query_world_directions(rays)
        energies = energies_coeff[index, :]
        return rays, energies

    @requires_matplotlib
    def plot(self, freq_bin=0, n_grid=100, ax=None, depth=False, offset=None):
        """
        Plot the directivity pattern at a given frequency.

        Parameters
        ----------
        freq_bin: int or float
            The frequency bin to plot if an int. Normalized frequency ``freq_hz / fs``
            if a float.
        n_grid: int
            The number of points to use for the interpolation grid
        ax: matplotlib.axes.Axes, optional
            The axes to plot on. If not provided, a new figure is created
        depth: bool
            If ``True``, directive response is both depicted by color and depth
            of the surface. If ``False``, then only the color map denotes the
            intensity. (default ``False``)
        offset: float
            An offset to apply to the directivity pattern

        Returns
        -------
        ax: matplotlib.axes.Axes
            The axes on which the directivity is plotted
        """
        import matplotlib.pyplot as plt

        if isinstance(freq_bin, float):
            n_fft = self._irs.shape[-1]
            freq_bin = int(freq_bin * n_fft)
        elif not isinstance(freq_bin, int):
            raise TypeError(
                f"freq_bin should be of type int or float (got {type(freq_bin)})."
            )

        cart = self.get_direction_vectors()
        length = np.abs(np.fft.rfft(self._irs, axis=-1)[:, freq_bin])

        # regrid the data on a 2D grid
        AZ, COL = np.meshgrid(
            np.linspace(0, 2 * np.pi, n_grid), np.linspace(0, np.pi, n_grid // 2)
        )
        # multiply by 0.99 to make sure the interpolation grid is inside the convex hull
        # of the original points, otherwise griddata returns NaN
        shrink_factor = 0.99
        while True:
            X = np.cos(AZ) * np.sin(COL) * shrink_factor
            Y = np.sin(AZ) * np.sin(COL) * shrink_factor
            Z = np.cos(COL) * shrink_factor
            grid = np.column_stack((X.flatten(), Y.flatten(), Z.flatten()))
            interp_len = griddata(cart, length, grid, method="linear")
            V = interp_len.reshape((n_grid // 2, n_grid))

            # there may be some nan
            if np.any(np.isnan(V)):
                shrink_factor *= 0.99
            else:
                break

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1, projection="3d")

        # Colour the plotted surface according to the sign of Y.
        cmap = plt.cm.ScalarMappable(cmap=plt.get_cmap("coolwarm"))
        cmap.set_clim(0, V.max())

        if depth:
            X *= V
            Y *= V
            Z *= V

        _ = ax.plot_surface(
            X, Y, Z, facecolors=cmap.to_rgba(V), linewidth=0, antialiased=False
        )

        return ax

    def _get_freq_bin_index(self, freq_bin):
        """
        Convert the ``freq_bin`` argument of the plotting methods to a bin index
        of the one-sided spectrum of the impulse responses.
        """
        n_fft = self._irs.shape[-1]
        n_bins = n_fft // 2 + 1

        if freq_bin is None:
            # closest bin to 1 kHz, or the last bin if 1 kHz is above Nyquist
            freq_bin = min(int(round(1000.0 / self.fs * n_fft)), n_bins - 1)
        elif isinstance(freq_bin, (float, np.floating)):
            if not np.isfinite(freq_bin) or freq_bin < 0:
                raise ValueError(
                    f"freq_bin should be a finite value in [0, 0.5] (got {freq_bin})."
                )
            freq_bin = int(freq_bin * n_fft)
        elif isinstance(freq_bin, (int, np.integer)) and not isinstance(
            freq_bin, (bool, np.bool_)
        ):
            freq_bin = int(freq_bin)
        else:
            raise TypeError(
                f"freq_bin should be of type int or float (got {type(freq_bin)})."
            )

        if not (0 <= freq_bin < n_bins):
            raise ValueError(
                f"freq_bin should be in the range [0, {n_bins}) (got {freq_bin})."
            )

        return freq_bin

    @requires_matplotlib
    def plot_response(
        self,
        azimuth,
        colatitude=None,
        degrees=True,
        ax=None,
        offset=None,
        freq_bin=None,
    ):
        """
        Plot the magnitude of the directivity response at specified angles.

        This is the counterpart of the method of the same name of the analytic
        directivities, used by :py:meth:`pyroomacoustics.Room.plot`. The
        measured response depends on frequency, so the magnitude is drawn at a
        single frequency bin of the spectrum of the impulse responses. It is
        normalized by its maximum over all measured directions, so that the
        drawn pattern peaks at one, as the analytic patterns do. For each
        requested angle, the closest measured direction is used, as in
        :py:meth:`get_response`.

        Parameters
        ----------
        azimuth : array_like
            Azimuth values for plotting.
        colatitude : array_like, optional
            Colatitude values for plotting. If not provided, 2D plot.
        degrees : bool
            Whether provided values are in degrees (True) or radians (False).
        ax : axes object
        offset : list
            3-D coordinates of the point where the response needs to be plotted.
        freq_bin : int or float, optional
            The frequency bin to plot if an int. Normalized frequency
            ``freq_hz / fs`` if a float. By default, the bin closest to 1 kHz
            is drawn. Note that :py:meth:`plot` defaults to bin 0 instead, so
            the two methods do not draw the same frequency unless ``freq_bin``
            is given.

        Returns
        -------
        ax : :py:class:`~matplotlib.axes.Axes`
        """
        import matplotlib.pyplot as plt

        freq_bin = self._get_freq_bin_index(freq_bin)

        # magnitude at the chosen bin for every measured direction
        magnitude = np.abs(np.fft.rfft(self._irs, axis=-1)[:, freq_bin])
        if magnitude.max() > 0:
            magnitude = magnitude / magnitude.max()

        if offset is not None:
            x_offset = offset[0]
            y_offset = offset[1]
        else:
            x_offset = 0
            y_offset = 0

        if degrees:
            azimuth = np.radians(azimuth)

        if colatitude is not None:
            if degrees:
                colatitude = np.radians(colatitude)

            if ax is None:
                fig = plt.figure()
                ax = fig.add_subplot(1, 1, 1, projection="3d")

            if offset is not None:
                z_offset = offset[2]
            else:
                z_offset = 0

            # look up the closest measured direction for every point of the grid
            AZI, COL = np.meshgrid(azimuth, colatitude)
            cart = spher2cart(AZI.flatten(), COL.flatten())
            index = self._query_world_directions(cart.T)
            RESP = magnitude[index].reshape(AZI.shape)

            # create surface plot, need cartesian coordinates
            X = RESP * np.sin(COL) * np.cos(AZI) + x_offset
            Y = RESP * np.sin(COL) * np.sin(AZI) + y_offset
            Z = RESP * np.cos(COL) + z_offset

            ax.plot_surface(X, Y, Z)

            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")

        else:
            if ax is None:
                fig = plt.figure()
                ax = plt.subplot(111)

            # response in the horizontal plane
            cart = spher2cart(azimuth)
            index = self._query_world_directions(cart.T)
            RESP = magnitude[index]

            X = RESP * np.cos(azimuth) + x_offset
            Y = RESP * np.sin(azimuth) + y_offset
            ax.plot(X, Y)

        return ax


class MeasuredDirectivityFile:
    """
    This class reads measured directivities from a
    `SOFA`_ format file.
    Optionally, it can perform interpolation of the impulse responses onto a finer grid.
    The interpolation is done in the spherical harmonics domain.


    Parameters
    --------------
    path : (string)
        Path towards the specific DIRPAT file
    fs: (int)
        The desired sampling frequency. If the impulse responses were stored at
        a different sampling frequency, they are resampled at ``fs``.
    interp_order: (int)
        The order of spherical harmonics to use for interpolation.
        If ``None`` interpolation is not used.
    interp_n_points: (int)
        Number of points for the interpolation grid. The interpolation grid is a
        Fibonnaci pseudo-uniform sampling of the sphere.
    file_reader_callback: (callable)
        A callback function that reads the SOFA file and returns the impulse responses
        The signature should be the same as the function `open_sofa_file`
    mic_labels: (list of strings)
        List of labels for the microphones. If not provided, the labels are simply the
        indices of the microphones in the array
    source_labels: (list of strings)
        List of labels for the sources. If not provided, the labels are simply the
        indices of the measurements in the array
    """

    def __init__(
        self,
        path,
        fs=None,
        interp_order=None,
        interp_n_points=1000,
        file_reader_callback=None,
        mic_labels=None,
        source_labels=None,
    ):
        self.path = Path(path)

        if file_reader_callback is None:
            # default reader is for SOFA files
            file_reader_callback = open_sofa_file

        (
            self.impulse_responses,  # (n_sources, n_mics, taps)
            self.fs,
            self.source_locs,  # (3, n_sources), spherical coordinates
            self.mic_locs,  # (3, n_mics), cartesian coordinates
            src_labels_file,
            mic_labels_file,
        ) = file_reader_callback(
            path=self.path,
            fs=fs,
        )

        if mic_labels is None:
            self.mic_labels = mic_labels_file
        else:
            if len(mic_labels) != self.mic_locs.shape[1]:
                raise ValueError(
                    f"Number of labels provided ({len(mic_labels)}) does not match the "
                    f"number of microphones ({self.mic_locs.shape[1]})"
                )
            self.mic_labels = mic_labels

        if source_labels is None:
            self.source_labels = src_labels_file
        else:
            if len(source_labels) != self.source_locs.shape[1]:
                raise ValueError(
                    f"Number of labels provided ({len(source_labels)}) does not match "
                    f"the number of sources ({self.source_locs.shape[1]})"
                )
            self.source_labels = source_labels

        self.interp_order = interp_order
        self.interp_n_points = interp_n_points

        self._ir_interp_cache = {}
        self._src_grid_cache = None
        self._mic_grid_cache = None
        self._local_kdtree_cache = {}
        self._areas_cache = {}
        self._band_energy_cache = {}
        self._triangulation_cache = {}
        self._min_phase_cache = {}
        self._cache_lock = _SharedLock()
        if interp_order is not None:
            self.interp_grid = GridSphere(
                cartesian_points=fibonacci_spherical_sampling(n_points=interp_n_points)
            )
        else:
            self.interp_grid = None

    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._cache_lock is None:
            self._cache_lock = _SharedLock()

    def _get_shared_grid_caches(self, grid_key, grid):
        with self._cache_lock:
            kdtree = self._local_kdtree_cache.get(grid_key)
            if kdtree is None:
                kdtree = cKDTree(
                    np.ascontiguousarray(grid.cartesian.T, dtype=np.float64)
                )
                self._local_kdtree_cache[grid_key] = kdtree
            areas_cache = self._areas_cache.setdefault(grid_key, {})
            tri_cache = self._triangulation_cache.setdefault(grid_key, {})
            return kdtree, areas_cache, tri_cache

    def _interpolate(self, type, mid, grid, impulse_responses):
        if self.interp_order is None:
            return grid, impulse_responses

        label = f"{type}_{mid}"

        if label not in self._ir_interp_cache:
            self._ir_interp_cache[label], _ = spherical_interpolation(
                grid,
                impulse_responses,
                self.interp_grid,
                spherical_harmonics_order=self.interp_order,
                axis=-2,
            )

        return self.interp_grid, self._ir_interp_cache[label]

    def _get_measurement_index(self, meas_id, labels):
        if isinstance(meas_id, int):
            return meas_id
        elif labels is not None:
            idx = labels.index(meas_id)
            if idx >= 0:
                return idx
            else:
                raise KeyError(f"Measurement id {meas_id} not found")

        raise ValueError(f"Measurement id {meas_id} not found")

    def get_mic_position(self, measurement_id):
        """
        Get the position of source with id `measurement_id`

        Parameters
        ----------
        measurement_id: int or str
            The id of the source
        """
        mid = self._get_measurement_index(measurement_id, self.mic_labels)

        if not (0 <= mid < self.mic_locs.shape[1]):
            raise ValueError(f"Microphone id {mid} not found")

        return self.mic_locs[:, mid]

    def get_source_position(self, measurement_id):
        """
        Get the position of source with id `measurement_id`

        Parameters
        ----------
        measurement_id: int or str
            The id of the source
        """
        mid = self._get_measurement_index(measurement_id, self.source_labels)

        if not (0 <= mid < self.source_locs.shape[1]):
            raise ValueError(f"Source id {mid} not found")

        # convert to cartesian since the sources are stored by
        # default in spherical coordinates
        pos = spher2cart(*self.source_locs[:, mid])

        return pos

    def get_mic_directivity(self, measurement_id, orientation):
        """
        Get a directivity for a microphone

        Parameters
        ----------
        measurement_id: int or str
            The id of the microphone
        orientation: Rotation3D
            The orientation of the directivity pattern
        """
        mid = self._get_measurement_index(measurement_id, self.mic_labels)

        if not (0 <= mid < self.mic_locs.shape[1]):
            raise ValueError(f"Microphone id {mid} not found")

        # select the measurements corresponding to the mic id
        ir = self.impulse_responses[:, mid, :]
        with self._cache_lock:
            if self._src_grid_cache is None:
                self._src_grid_cache = GridSphere(spherical_points=self.source_locs[:2])
            src_grid = self._src_grid_cache

        # interpolate the IR
        grid, ir = self._interpolate("mic", mid, src_grid, ir)

        grid_key = "interp" if self.interp_order is not None else "src"
        local_kdtree, areas_cache, tri_cache = self._get_shared_grid_caches(
            grid_key, grid
        )
        with self._cache_lock:
            band_cache = self._band_energy_cache.setdefault(("mic", mid), {})
            mp_cache = self._min_phase_cache.setdefault(("mic", mid), {})
        dir_obj = MeasuredDirectivity(
            orientation,
            grid,
            ir,
            self.fs,
            _local_kdtree=local_kdtree,
            _areas_cache=areas_cache,
            _band_energy_cache=band_cache,
            _triangulation_cache=tri_cache,
            _min_phase_cache=mp_cache,
            _cache_lock=self._cache_lock,
        )
        return dir_obj

    def get_source_directivity(self, measurement_id, orientation):
        """
        Get a directivity for a source

        Parameters
        ----------
        measurement_id: int or str
            The id of the source
        orientation: Rotation3D
            The orientation of the directivity pattern
        """
        mid = self._get_measurement_index(measurement_id, self.source_labels)

        if not (0 <= mid < self.source_locs.shape[1]):
            raise ValueError(f"Source id {mid} not found")

        # select the measurements corresponding to the mic id
        ir = self.impulse_responses[mid, :, :]

        # here we need to swap the coordinate types
        with self._cache_lock:
            if self._mic_grid_cache is None:
                mic_pos = np.array(cart2spher(self.mic_locs))
                self._mic_grid_cache = GridSphere(spherical_points=mic_pos[:2])
            mic_grid = self._mic_grid_cache

        # interpolate the IR
        grid, ir = self._interpolate("source", mid, mic_grid, ir)

        grid_key = "interp" if self.interp_order is not None else "mic"
        local_kdtree, areas_cache, tri_cache = self._get_shared_grid_caches(
            grid_key, grid
        )
        with self._cache_lock:
            band_cache = self._band_energy_cache.setdefault(("source", mid), {})
            mp_cache = self._min_phase_cache.setdefault(("source", mid), {})
        dir_obj = MeasuredDirectivity(
            orientation,
            grid,
            ir,
            self.fs,
            _local_kdtree=local_kdtree,
            _areas_cache=areas_cache,
            _band_energy_cache=band_cache,
            _triangulation_cache=tri_cache,
            _min_phase_cache=mp_cache,
            _cache_lock=self._cache_lock,
        )
        return dir_obj
