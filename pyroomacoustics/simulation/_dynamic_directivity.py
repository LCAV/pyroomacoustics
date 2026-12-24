# Dynamic directivity evaluation, rotation proxies, and overlap-save min-phase filtering
# Copyright (C) 2026  Robin Scheibler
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
"""Internal helpers for time-varying directivities and minimum-phase IR filtering."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import fftconvolve

from ..directivities import Directivity, MeasuredDirectivity, Rotation3D
from ..doa.utils import spher2cart
from .noise import _is_directional_directivity


def _is_multi_tap_ir(d: Optional[Directivity]) -> bool:
    """Return True if ``d`` is a multi-tap impulse-response directivity (e.g. HRTF)."""
    return d is not None and bool(d.is_impulse_response) and int(d.filter_len_ir) > 1


def _world_to_body_unit_dirs(
    world_dirs: np.ndarray, body_rotations: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform ``(n_paths, n_frames, 3)`` world unit vectors into transducer body
    coordinates via ``u_body = R_traj(t)^T @ u_world``.

    Supports both shared ``(n_frames, 3, 3)`` and per-path retarded
    ``(n_paths, n_frames, 3, 3)`` rotation tensors. Returns ``(u_body, safe)``.
    """
    if body_rotations.ndim == 4:
        u_body = np.einsum("pfji,pfj->pfi", body_rotations, world_dirs)
    else:
        u_body = np.einsum("fji,pfj->pfi", body_rotations, world_dirs)
    norms = np.linalg.norm(u_body, axis=-1, keepdims=True)
    safe = norms > 1e-12
    u_body = np.where(
        safe, u_body / np.where(safe, norms, 1.0), np.array([1.0, 0.0, 0.0])
    )
    return u_body, safe


def _eval_directivity_gains(
    directivity: Optional[Directivity],
    world_dirs: np.ndarray,
    body_rotations: np.ndarray,
) -> np.ndarray:
    """Evaluate scalar analytical directivity gains over ``(n_paths, n_frames, 3)``."""
    n_paths, n_frames, _ = world_dirs.shape
    if directivity is None:
        return np.ones((n_paths, n_frames), dtype=np.float64)

    u_body, safe = _world_to_body_unit_dirs(world_dirs, body_rotations)
    flat_dirs = np.ascontiguousarray(u_body.reshape(-1, 3), dtype=np.float64)
    raw_resp = np.asarray(
        directivity.get_response_cartesian(flat_dirs), dtype=np.float64
    )
    n_total = n_paths * n_frames
    if raw_resp.ndim >= 2 and raw_resp.shape[-1] > 1 and raw_resp.size != n_total:
        raise NotImplementedError(
            f"{type(directivity).__name__} returned multi-band/multi-tap "
            f"response of shape {raw_resp.shape}, which is not supported for "
            "dynamic rendering."
        )
    resp = np.squeeze(raw_resp)
    if resp.ndim == 0:
        out = np.full((n_paths, n_frames), float(resp), dtype=np.float64)
    elif resp.size == n_total:
        out = resp.reshape(n_paths, n_frames)
    else:
        raise NotImplementedError(
            f"{type(directivity).__name__} returned unexpected response shape "
            f"{raw_resp.shape} for {n_total} directions."
        )
    return np.where(safe[..., 0], out, 0.0)


class _RotatedDirectivity(Directivity):
    """
    Lightweight proxy wrapping a ``Directivity`` with an additional 3x3
    body-to-world rotation matrix ``R_traj`` for frozen RT anchor evaluation:
    ``R_eff = R_traj @ R_dir``.
    """

    def __init__(self, base: Directivity, rot_matrix: np.ndarray):
        self._base = base
        self._rot_matrix = np.array(rot_matrix, dtype=np.float64, copy=True)

    @property
    def is_impulse_response(self):
        return self._base.is_impulse_response

    @property
    def filter_len_ir(self):
        return self._base.filter_len_ir

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _RotatedDirectivity):
            return NotImplemented
        base_eq = (self._base is other._base) or bool(self._base == other._base)
        return base_eq and bool(np.array_equal(self._rot_matrix, other._rot_matrix))

    def get_response_cartesian(self, directions, magnitude=False):
        dirs = np.asarray(directions, dtype=np.float64)
        body_dirs = dirs @ self._rot_matrix
        try:
            return self._base.get_response_cartesian(body_dirs, magnitude=magnitude)
        except TypeError:
            return self._base.get_response_cartesian(body_dirs)

    def get_response(self, azimuth, colatitude=None, magnitude=False, degrees=True):
        if degrees:
            az = np.radians(azimuth)
            col = np.pi / 2.0 if colatitude is None else np.radians(colatitude)
        else:
            az = azimuth
            col = np.pi / 2.0 if colatitude is None else colatitude
        cart = spher2cart(az, col)
        return self.get_response_cartesian(np.atleast_2d(cart.T), magnitude=magnitude)

    def sample_rays(self, n_rays, rng=None, octave_bands=None):
        if octave_bands is not None:
            try:
                dirs, energies = self._base.sample_rays(
                    n_rays, rng=rng, octave_bands=octave_bands
                )
            except TypeError:
                try:
                    dirs, energies = self._base.sample_rays(n_rays, rng=rng)
                except TypeError:
                    dirs, energies = self._base.sample_rays(n_rays)
        else:
            try:
                dirs, energies = self._base.sample_rays(n_rays, rng=rng)
            except TypeError:
                dirs, energies = self._base.sample_rays(n_rays)
        world_dirs = np.asarray(dirs, dtype=np.float64) @ self._rot_matrix.T
        return world_dirs, energies


def rotate_directivity_for_anchor(
    d: Optional[Directivity], rot_matrix: np.ndarray
) -> Optional[Directivity]:
    """
    Return a static ``Directivity`` rotated by body-to-world ``rot_matrix``
    for a frozen RT anchor without mutating ``d``.
    """
    if d is None or not _is_directional_directivity(d):
        return d
    if np.allclose(rot_matrix, np.eye(3), atol=1e-12):
        return d
    if isinstance(d, MeasuredDirectivity):
        composed = rot_matrix @ d._orientation._rot_matrix
        return d.with_orientation(Rotation3D.from_matrix(composed))
    return _RotatedDirectivity(d, rot_matrix)


@dataclass(frozen=True)
class _DynamicIRTrack:
    """Compact barycentric minimum-phase IR directivity track for one pair."""

    # Shared read-only minimum-phase filter bank, shape (n_grid, ir_len), float64
    h_min_table: np.ndarray
    # Barycentric vertex indices into h_min_table, shape (n_paths, n_frames, 3), int32
    vertices: np.ndarray
    # Barycentric weights summing to 1, shape (n_paths, n_frames, 3), float64
    weights: np.ndarray
    # Per-path flag: True when (vertices, weights) are constant across all frames
    is_static_path: np.ndarray


def _eval_measured_ir_track(
    directivity: MeasuredDirectivity,
    world_dirs: np.ndarray,
    body_rotations: np.ndarray,
) -> Tuple[_DynamicIRTrack, np.ndarray]:
    """
    Evaluate spherical barycentric minimum-phase interpolation weights and
    smooth fractional onset delays (in samples) for a ``MeasuredDirectivity``
    over ``(n_paths, n_frames, 3)`` world unit directions.
    """
    n_paths, n_frames, _ = world_dirs.shape
    u_body, safe = _world_to_body_unit_dirs(world_dirs, body_rotations)
    flat_dirs = np.ascontiguousarray(u_body.reshape(-1, 3), dtype=np.float64)
    h_min, verts_flat, weights_flat, onset_flat = (
        directivity.get_min_phase_interpolation(flat_dirs)
    )

    verts = np.ascontiguousarray(
        verts_flat.reshape(n_paths, n_frames, 3), dtype=np.int32
    )
    weights = np.ascontiguousarray(
        weights_flat.reshape(n_paths, n_frames, 3), dtype=np.float64
    )
    onset = np.ascontiguousarray(
        onset_flat.reshape(n_paths, n_frames), dtype=np.float64
    )
    if not np.all(safe):
        weights = np.where(safe, weights, 0.0)
        onset = np.where(safe[..., 0], onset, 0.0)

    if n_frames <= 1:
        is_static = np.ones(n_paths, dtype=bool)
    else:
        same_v = np.all(verts == verts[:, :1, :], axis=(1, 2))
        same_w = np.all(np.abs(weights - weights[:, :1, :]) <= 1e-7, axis=(1, 2))
        is_static = np.ascontiguousarray(same_v & same_w, dtype=bool)

    return (
        _DynamicIRTrack(
            h_min_table=h_min,
            vertices=verts,
            weights=weights,
            is_static_path=is_static,
        ),
        onset,
    )


def _eval_track_for_path(
    track: _DynamicIRTrack, path_idx: int, static_only: bool
) -> np.ndarray:
    """Reconstruct either a 1D static IR ``(L,)`` or per-frame ``(n_frames, L)``."""
    if static_only:
        v = track.vertices[path_idx, 0]
        w = track.weights[path_idx, 0]
        return np.einsum("a,al->l", w, track.h_min_table[v])
    v = track.vertices[path_idx]
    w = track.weights[path_idx]
    return np.einsum("fa,fal->fl", w, track.h_min_table[v])


def _eval_path_minphase_irs(
    mic_track: Optional[_DynamicIRTrack],
    src_track: Optional[_DynamicIRTrack],
    path_idx: int,
) -> Tuple[np.ndarray, bool]:
    """
    Build the effective minimum-phase directivity filter(s) for ``path_idx``.

    Returns ``(h_eff, is_static)`` where ``h_eff`` has shape ``(L,)`` when
    ``is_static=True`` and ``(n_frames, L)`` otherwise.
    """
    ref_track = mic_track if mic_track is not None else src_track
    assert ref_track is not None
    n_frames = ref_track.vertices.shape[1]
    mic_static = True if mic_track is None else bool(mic_track.is_static_path[path_idx])
    src_static = True if src_track is None else bool(src_track.is_static_path[path_idx])

    if n_frames <= 1 or (mic_static and src_static):
        h0: Optional[np.ndarray] = None
        if mic_track is not None:
            h0 = _eval_track_for_path(mic_track, path_idx, static_only=True)
        if src_track is not None:
            hs0 = _eval_track_for_path(src_track, path_idx, static_only=True)
            h0 = hs0 if h0 is None else fftconvolve(h0, hs0)
        assert h0 is not None
        return h0, True

    h_mic = (
        _eval_track_for_path(mic_track, path_idx, static_only=mic_static)
        if mic_track is not None
        else None
    )
    h_src = (
        _eval_track_for_path(src_track, path_idx, static_only=src_static)
        if src_track is not None
        else None
    )

    if h_mic is not None and h_src is not None:
        len_m = h_mic.shape[-1]
        len_s = h_src.shape[-1]
        ir_len = len_m + len_s - 1
        n_c = sp_fft.next_fast_len(ir_len, real=True)
        H_m = (
            sp_fft.rfft(h_mic, n=n_c)[None, :]
            if h_mic.ndim == 1
            else sp_fft.rfft(h_mic, n=n_c, axis=-1)
        )
        H_s = (
            sp_fft.rfft(h_src, n=n_c)[None, :]
            if h_src.ndim == 1
            else sp_fft.rfft(h_src, n=n_c, axis=-1)
        )
        return sp_fft.irfft(H_m * H_s, n=n_c, axis=-1)[:, :ir_len], False

    h_frames = h_mic if h_mic is not None else h_src
    assert h_frames is not None
    return h_frames, False


def _apply_time_varying_minphase_ir(
    x_p: np.ndarray,
    path_idx: int,
    mic_track: Optional[_DynamicIRTrack],
    src_track: Optional[_DynamicIRTrack],
    hop_samples: float,
    out_buf: np.ndarray,
) -> None:
    """
    Filter a single ITD-aligned VDL path stream ``x_p`` through its smoothly
    time-varying minimum-phase directivity filter(s) via batched FFT
    overlap-add with exact raised-cosine output crossfading, accumulating into
    ``out_buf``.
    """
    n_out = out_buf.shape[0]
    if n_out == 0:
        return

    h_eff, is_static = _eval_path_minphase_irs(mic_track, src_track, path_idx)
    if is_static:
        if np.any(h_eff != 0.0):
            out_buf += fftconvolve(x_p, h_eff)[:n_out]
        return

    h_frames = h_eff
    n_frames, ir_len = h_frames.shape

    # Canonical UNCLAMPED frame starts matching C++ vdl_render so short signals
    # (n_out < duration * fs) preserve exact physical crossfade timing.
    starts_raw = [0] + [
        max(0, int(math.ceil(float(j) * hop_samples))) for j in range(1, n_frames)
    ]

    fade_cache: Dict[int, np.ndarray] = {}

    def _get_fade(full_length: int, n_seg: int) -> np.ndarray:
        vec = fade_cache.get(full_length)
        if vec is None:
            alpha = np.arange(full_length, dtype=np.float64) / float(full_length)
            vec = 0.5 * (1.0 - np.cos(math.pi * alpha))
            fade_cache[full_length] = vec
        return vec[:n_seg]

    # Collect interior frames (j = 0 .. n_frames - 2) overlapping [0, n_out).
    interior_jobs: List[Tuple[int, int, int, int, int, int]] = []
    max_span = 0
    for j in range(n_frames - 1):
        s_prev_raw = starts_raw[j - 1] if j > 0 else 0
        s_curr_raw = starts_raw[j]
        s_next_raw = starts_raw[j + 1]
        if s_prev_raw >= n_out or s_prev_raw >= s_next_raw:
            continue
        out_lo = s_prev_raw
        out_hi = min(n_out, s_next_raw)
        if out_lo >= out_hi:
            continue
        max_span = max(max_span, out_hi - out_lo)
        interior_jobs.append(
            (
                j,
                out_lo,
                s_curr_raw,
                out_hi,
                s_curr_raw - s_prev_raw,
                s_next_raw - s_curr_raw,
            )
        )

    if interior_jobs:
        n_fft = sp_fft.next_fast_len(max_span + ir_len - 1, real=True)
        batch_size = 128
        for b0 in range(0, len(interior_jobs), batch_size):
            batch = interior_jobs[b0 : b0 + batch_size]
            x_mat = np.zeros((len(batch), n_fft), dtype=np.float64)
            h_idx = [job[0] for job in batch]
            for bi, (_, out_lo, _, out_hi, _, _) in enumerate(batch):
                in_lo = max(0, out_lo - (ir_len - 1))
                pad_left = (ir_len - 1) - (out_lo - in_lo)
                seg = x_p[in_lo:out_hi]
                x_mat[bi, pad_left : pad_left + seg.shape[0]] = seg
            y_mat = sp_fft.irfft(
                sp_fft.rfft(x_mat, n=n_fft, axis=-1)
                * sp_fft.rfft(h_frames[h_idx], n=n_fft, axis=-1),
                n=n_fft,
                axis=-1,
            )
            for bi, (j, out_lo, s_curr_raw, out_hi, b_in_full, b_out_full) in enumerate(
                batch
            ):
                y_val = y_mat[bi, ir_len - 1 : ir_len - 1 + (out_hi - out_lo)]
                s_curr = min(out_hi, s_curr_raw)
                n_in = max(0, s_curr - out_lo)
                if j > 0 and n_in > 0 and b_in_full > 0:
                    out_buf[out_lo:s_curr] += _get_fade(b_in_full, n_in) * y_val[:n_in]
                n_out_seg = out_hi - s_curr
                if n_out_seg > 0 and b_out_full > 0:
                    out_buf[s_curr:out_hi] += (
                        1.0 - _get_fade(b_out_full, n_out_seg)
                    ) * y_val[n_in : n_in + n_out_seg]

    # Final frame j = n_frames - 1: fade in over [s_prev_raw, min(n_out, s_last_raw)),
    # hold 1.0 over [s_last_raw, n_out).
    s_prev_raw = starts_raw[n_frames - 2] if n_frames >= 2 else 0
    s_last_raw = starts_raw[n_frames - 1]
    if s_prev_raw < n_out:
        in_lo = max(0, s_prev_raw - (ir_len - 1))
        offset = s_prev_raw - in_lo
        y_conv = fftconvolve(x_p[in_lo:n_out], h_frames[n_frames - 1])
        y_val = y_conv[offset : offset + (n_out - s_prev_raw)]
        b_in_full = s_last_raw - s_prev_raw
        s_last = min(n_out, s_last_raw)
        n_in = max(0, s_last - s_prev_raw)
        if n_in > 0 and b_in_full > 0:
            out_buf[s_prev_raw:s_last] += _get_fade(b_in_full, n_in) * y_val[:n_in]
        if s_last < n_out:
            out_buf[s_last:n_out] += y_val[n_in:]
