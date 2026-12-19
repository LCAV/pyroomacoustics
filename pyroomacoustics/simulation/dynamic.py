# Dynamic (moving source / moving receiver) ISM + VDL simulation engine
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
"""Dynamic (time-varying) ISM path tracking and C++ VDL rendering."""

import concurrent.futures
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import fftconvolve, sosfiltfilt

from .. import libroom
from ..directivities import Directivity, MeasuredDirectivity, Rotation3D
from ..doa import spher2cart
from .config import DynamicConfig, SeedLike
from .geometry import AnechoicGeometry, RoomGeometry, ShoeBoxGeometry
from .noise import DiffuseNoise, Noise, _is_directional_directivity, _resolve_rng
from .result import (
    NoiseInput,
    RenderResult,
    _check_index,
    _normalize_noises,
    _validate_channel_counts,
)
from .trajectory import Trajectory
from .transducers import Microphone, Source


def _raised_cosine_smooth(vis: np.ndarray, fade_frames: int) -> np.ndarray:
    """
    Smooth binary visibility array ``(n_paths, n_frames)`` across occlusion
    transitions using a normalized raised-cosine kernel with edge padding so
    continuously visible paths stay identically ``1.0`` at ``t = 0`` and ``t = T``.
    """
    vis_f = np.asarray(vis, dtype=np.float64)
    if fade_frames <= 1 or vis_f.shape[1] <= 1:
        return vis_f.copy()

    k = int(fade_frames)
    if k % 2 == 0:
        k += 1
    half = k // 2
    idx = np.arange(k, dtype=np.float64)
    kernel = 0.5 * (1.0 - np.cos(2.0 * math.pi * (idx + 1.0) / (k + 1.0)))
    kernel /= float(np.sum(kernel))

    out = np.empty_like(vis_f)
    for p in range(vis_f.shape[0]):
        row = vis_f[p]
        # Fast path: constant visibility across all frames
        if np.all(row == row[0]):
            out[p] = row
        else:
            padded = np.pad(row, (half, half), mode="edge")
            out[p] = np.convolve(padded, kernel, mode="valid")
    return out


def _eval_pos_clamped(
    obj: Union[Source, Microphone], t: np.ndarray, max_time: Optional[float] = None
) -> np.ndarray:
    """Evaluate transducer position while safely clamping to Trajectory bounds."""
    if isinstance(obj.position, Trajectory):
        tr = obj.position
        t_hi = tr.t_end if max_time is None else min(tr.t_end, max_time)
        t_hi = max(tr.t_start, t_hi)
        return tr.position_at(np.clip(t, tr.t_start, t_hi))
    return obj.position_at(t)


def _eval_rot_clamped(
    obj: Union[Source, Microphone], t: np.ndarray, max_time: Optional[float] = None
) -> np.ndarray:
    """Evaluate transducer rotation while safely clamping to Trajectory bounds."""
    if isinstance(obj.position, Trajectory):
        tr = obj.position
        t_hi = tr.t_end if max_time is None else min(tr.t_end, max_time)
        t_hi = max(tr.t_start, t_hi)
        return tr.rotation_at(np.clip(t, tr.t_start, t_hi))
    return obj.rotation_at(t)


def _validate_num_threads(num_threads: Optional[int], default: int) -> int:
    if num_threads is None:
        return default
    if isinstance(num_threads, (bool, np.bool_)) or not isinstance(
        num_threads, (int, np.integer)
    ):
        raise TypeError(
            f"`num_threads` must be an integer >= 1 or None (got {type(num_threads).__name__})."
        )
    val = int(num_threads)
    if val < 1:
        raise ValueError(f"`num_threads` must be >= 1 (got {val}).")
    return val


def _normalize_render_signals(
    signals, n_tx: int, delays, fs: float, duration: float
) -> Tuple[List[Optional[np.ndarray]], List[int], int]:
    """Validate and normalize input signals and onset delays for DynamicResult."""
    sig_list: List[Optional[np.ndarray]]
    if isinstance(signals, np.ndarray):
        if np.iscomplexobj(signals):
            raise TypeError("`signals` must be real-valued (got complex dtype).")
        if signals.ndim == 1:
            if n_tx != 1:
                raise ValueError(
                    f"1D signal provided, but DynamicResult has {n_tx} source channels."
                )
            sig_list = [np.asarray(signals, dtype=np.float64)]
        elif signals.ndim == 2:
            if signals.shape[0] != n_tx:
                raise ValueError(
                    f"2D signals array has {signals.shape[0]} rows, expected {n_tx}."
                )
            sig_list = [np.asarray(signals[s], dtype=np.float64) for s in range(n_tx)]
        else:
            raise ValueError(
                f"signals must be 1D, 2D, or a sequence of 1D arrays (got ndim={signals.ndim})."
            )
    elif isinstance(signals, Sequence) and not isinstance(
        signals, (str, bytes, bytearray, memoryview)
    ):
        if n_tx == 1 and len(signals) > 0 and np.isscalar(signals[0]):
            raw_arr = np.asarray(signals)
            if np.iscomplexobj(raw_arr):
                raise TypeError("`signals` must be real-valued (got complex dtype).")
            sig_list = [raw_arr.astype(np.float64, copy=False)]
        else:
            if len(signals) != n_tx:
                raise ValueError(
                    f"Expected {n_tx} source signal(s), got {len(signals)}."
                )
            sig_list = []
            for idx, s in enumerate(signals):
                if s is None:
                    sig_list.append(None)
                    continue
                raw_s = np.asarray(s)
                if np.iscomplexobj(raw_s):
                    raise TypeError(
                        f"signals[{idx}] must be real-valued (got complex dtype)."
                    )
                arr = raw_s.astype(np.float64, copy=False)
                if arr.ndim != 1:
                    raise ValueError(
                        f"signals[{idx}] must be 1D (got shape {arr.shape})."
                    )
                sig_list.append(arr)
    else:
        raise TypeError(
            "signals must be a 1D/2D numpy array or a sequence of 1D arrays."
        )

    if delays is None:
        delay_sec = [0.0] * n_tx
    elif isinstance(delays, np.ndarray) and delays.ndim == 0:
        if delays.dtype == np.bool_ or np.iscomplexobj(delays):
            raise TypeError("`delays` must be real numbers (got bool or complex).")
        if n_tx != 1:
            raise ValueError(
                f"Scalar delay provided, but DynamicResult has {n_tx} source channels."
            )
        delay_sec = [float(delays.item())]
    elif isinstance(delays, (int, float, np.number)) and not isinstance(
        delays, (bool, np.bool_, complex, np.complexfloating)
    ):
        if n_tx != 1:
            raise ValueError(
                f"Scalar delay provided, but DynamicResult has {n_tx} source channels."
            )
        delay_sec = [float(delays)]
    elif isinstance(delays, np.ndarray):
        if delays.ndim != 1:
            raise ValueError(f"`delays` array must be 1D (got shape {delays.shape}).")
        if delays.dtype == np.bool_ or np.iscomplexobj(delays):
            raise TypeError("`delays` must contain real numbers (got bool or complex).")
        if delays.shape[0] != n_tx:
            raise ValueError(f"Expected {n_tx} delay value(s), got {delays.shape[0]}.")
        delay_sec = [float(d) for d in delays]
    elif isinstance(delays, Sequence) and not isinstance(
        delays, (str, bytes, bytearray, memoryview)
    ):
        if len(delays) != n_tx:
            raise ValueError(f"Expected {n_tx} delay value(s), got {len(delays)}.")
        delay_sec = []
        for idx, d in enumerate(delays):
            if isinstance(
                d, (bool, np.bool_, complex, np.complexfloating)
            ) or not isinstance(d, (int, float, np.number)):
                raise TypeError(
                    f"delays[{idx}] must be a real number (got {type(d).__name__})."
                )
            delay_sec.append(float(d))
    else:
        raise TypeError("delays must be None, a scalar float, or a sequence of floats.")

    delay_samples: List[int] = []
    max_active_samples = 0
    # Allow a 1-sample rounding margin for exact duration * fs signals.
    max_allowed_samples = int(math.ceil(duration * fs)) + 1

    for idx, (sig, d_sec) in enumerate(zip(sig_list, delay_sec)):
        if not math.isfinite(d_sec) or d_sec < 0.0:
            raise ValueError(f"delays[{idx}] must be finite and >= 0 (got {d_sec}).")
        d_samp = int(math.floor(d_sec * fs))
        delay_samples.append(d_samp)
        if sig is None or sig.shape[0] == 0:
            sig_list[idx] = None
            continue
        if not np.all(np.isfinite(sig)):
            raise ValueError(f"signals[{idx}] contains non-finite values.")
        end_samp = d_samp + sig.shape[0]
        if end_samp > max_allowed_samples:
            raise ValueError(
                f"Source channel {idx} signal + onset delay ({end_samp / fs:.4f} s) "
                f"exceeds DynamicResult.duration ({duration:.4f} s)."
            )
        if end_samp > max_active_samples:
            max_active_samples = end_samp

    return sig_list, delay_samples, max_active_samples


def _eval_directivity_gains(
    directivity: Optional[Directivity],
    world_dirs: np.ndarray,
    body_rotations: np.ndarray,
) -> np.ndarray:
    """
    Evaluate scalar analytical directivity gains over ``(n_paths, n_frames, 3)``
    world unit directions, rotating into the transducer's body frame via
    ``u_body = R_traj(t)^T @ u_world``.

    Supports both shared ``(n_frames, 3, 3)`` and per-path retarded
    ``(n_paths, n_frames, 3, 3)`` rotation tensors.
    """
    n_paths, n_frames, _ = world_dirs.shape
    if directivity is None:
        return np.ones((n_paths, n_frames), dtype=np.float64)

    # Rotate world vectors into body frame: u_body[p, f] = R.T @ u_world[p, f]
    if body_rotations.ndim == 4:
        u_body = np.einsum("pfji,pfj->pfi", body_rotations, world_dirs)
    else:
        u_body = np.einsum("fji,pfj->pfi", body_rotations, world_dirs)
    norms = np.linalg.norm(u_body, axis=-1, keepdims=True)
    safe = norms > 1e-12
    u_body = np.where(
        safe, u_body / np.where(safe, norms, 1.0), np.array([1.0, 0.0, 0.0])
    )

    # Directivity.get_response_cartesian expects (N, 3)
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


def _is_multi_tap_ir(d: Optional[Directivity]) -> bool:
    """Return True if ``d`` is a multi-tap impulse-response directivity (e.g. HRTF)."""
    return d is not None and bool(d.is_impulse_response) and int(d.filter_len_ir) > 1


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

    def sample_rays(self, n_rays, rng=None):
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


def select_rt_anchor_times(
    sources: Tuple[Source, ...],
    mics: Tuple[Microphone, ...],
    t_active: np.ndarray,
    duration: float,
    rt_max_dist: float,
    rt_max_angle: float,
) -> np.ndarray:
    """
    Select coarse RT anchor timestamps in ``[0, duration]`` whenever any
    transducer displaces by ``>= rt_max_dist`` meters or any directional
    transducer rotates by ``>= rt_max_angle`` degrees since the previous anchor.
    """
    n_act = t_active.shape[0]
    if n_act <= 1:
        return np.array([0.0], dtype=np.float64)

    all_objs: List[Union[Source, Microphone]] = [*sources, *mics]
    pos_tracks = [
        _eval_pos_clamped(obj, t_active, max_time=duration) for obj in all_objs
    ]
    is_dir_flags = [
        any(_is_directional_directivity(d) for d in obj.directivities)
        for obj in all_objs
    ]
    rot_tracks: List[Optional[np.ndarray]] = [
        _eval_rot_clamped(obj, t_active, max_time=duration) if is_dir else None
        for obj, is_dir in zip(all_objs, is_dir_flags)
    ]

    anchor_indices = [0]
    ref_pos = [p[0] for p in pos_tracks]
    ref_rot = [r[0] if r is not None else None for r in rot_tracks]
    last_still_idx = 0

    for j in range(1, n_act):
        max_disp = 0.0
        max_angle = 0.0
        for o_idx in range(len(all_objs)):
            disp = float(np.linalg.norm(pos_tracks[o_idx][j] - ref_pos[o_idx]))
            if disp > max_disp:
                max_disp = disp
            r_track = rot_tracks[o_idx]
            if r_track is not None:
                r_ref = ref_rot[o_idx]
                assert r_ref is not None
                tr_val = float(np.trace(r_ref.T @ r_track[j]))
                angle_deg = math.degrees(
                    math.acos(max(-1.0, min(1.0, 0.5 * (tr_val - 1.0))))
                )
                if angle_deg > max_angle:
                    max_angle = angle_deg
        if max_disp <= 1e-9 and max_angle <= 1e-6:
            last_still_idx = j
        elif max_disp >= rt_max_dist or max_angle >= rt_max_angle:
            # Insert a pre-motion anchor at the end of any stationary hold so
            # RT crossfading never starts prematurely before motion begins.
            if last_still_idx > anchor_indices[-1]:
                anchor_indices.append(last_still_idx)
            anchor_indices.append(j)
            ref_pos = [p[j] for p in pos_tracks]
            ref_rot = [r[j] if r is not None else None for r in rot_tracks]
            last_still_idx = j

    # Always include final timestamp if any transducer moved/rotated since last anchor.
    last_idx = n_act - 1
    if anchor_indices[-1] != last_idx:
        moved_since_last = False
        for o_idx in range(len(all_objs)):
            if (
                float(np.linalg.norm(pos_tracks[o_idx][last_idx] - ref_pos[o_idx]))
                > 1e-9
            ):
                moved_since_last = True
                break
            r_track = rot_tracks[o_idx]
            if r_track is not None:
                r_ref = ref_rot[o_idx]
                assert r_ref is not None
                tr_val = float(np.trace(r_ref.T @ r_track[last_idx]))
                angle_deg = math.degrees(
                    math.acos(max(-1.0, min(1.0, 0.5 * (tr_val - 1.0))))
                )
                if angle_deg > 1e-6:
                    moved_since_last = True
                    break
        if moved_since_last:
            if last_still_idx > anchor_indices[-1]:
                anchor_indices.append(last_still_idx)
            anchor_indices.append(last_idx)

    times = np.array([float(t_active[i]) for i in anchor_indices], dtype=np.float64)
    times.setflags(write=False)
    return times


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


@dataclass(frozen=True)
class _DynamicRTData:
    """Coarse spatial/angular RT anchor RIRs for equal-power crossfaded late tail."""

    # Strictly increasing anchor timestamps in seconds, shape (n_anchors,), float64
    anchor_times: np.ndarray
    # Per-anchor RT RIR arrays, each shape (n_rx, n_tx, L_a), float64 (zero-latency, fdl=0)
    anchor_rirs: Tuple[np.ndarray, ...]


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
    if body_rotations.ndim == 4:
        u_body = np.einsum("pfji,pfj->pfi", body_rotations, world_dirs)
    else:
        u_body = np.einsum("fji,pfj->pfi", body_rotations, world_dirs)
    norms = np.linalg.norm(u_body, axis=-1, keepdims=True)
    safe = norms > 1e-12
    u_body = np.where(
        safe, u_body / np.where(safe, norms, 1.0), np.array([1.0, 0.0, 0.0])
    )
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

    mic_static = True if mic_track is None else bool(mic_track.is_static_path[path_idx])
    src_static = True if src_track is None else bool(src_track.is_static_path[path_idx])
    ref_track = mic_track if mic_track is not None else src_track
    assert ref_track is not None
    n_frames = ref_track.vertices.shape[1]

    def _eval_single_frame_ir(track: _DynamicIRTrack, frame_idx: int) -> np.ndarray:
        v = track.vertices[path_idx, frame_idx]
        w = track.weights[path_idx, frame_idx]
        return np.einsum("a,al->l", w, track.h_min_table[v])

    # Fast LTI path when direction is constant across all control frames.
    if n_frames <= 1 or (mic_static and src_static):
        h0: Optional[np.ndarray] = None
        if mic_track is not None:
            h0 = _eval_single_frame_ir(mic_track, 0)
        if src_track is not None:
            hs0 = _eval_single_frame_ir(src_track, 0)
            h0 = hs0 if h0 is None else fftconvolve(h0, hs0)
        assert h0 is not None
        if np.any(h0 != 0.0):
            conv = fftconvolve(x_p, h0)
            out_buf += conv[:n_out]
        return

    # Reconstruct per-frame minimum-phase filters h_frames (n_frames, L).
    h_mic: Optional[np.ndarray] = None
    h_mic_static: Optional[np.ndarray] = None
    if mic_track is not None:
        if mic_static:
            h_mic_static = _eval_single_frame_ir(mic_track, 0)
        else:
            v_m = mic_track.vertices[path_idx]  # (n_frames, 3)
            w_m = mic_track.weights[path_idx]  # (n_frames, 3)
            h_mic = np.einsum("fa,fal->fl", w_m, mic_track.h_min_table[v_m])

    h_src: Optional[np.ndarray] = None
    h_src_static: Optional[np.ndarray] = None
    if src_track is not None:
        if src_static:
            h_src_static = _eval_single_frame_ir(src_track, 0)
        else:
            v_s = src_track.vertices[path_idx]
            w_s = src_track.weights[path_idx]
            h_src = np.einsum("fa,fal->fl", w_s, src_track.h_min_table[v_s])

    if mic_track is not None and src_track is not None:
        len_m = h_mic_static.shape[0] if h_mic_static is not None else h_mic.shape[1]
        len_s = h_src_static.shape[0] if h_src_static is not None else h_src.shape[1]
        ir_len = len_m + len_s - 1
        n_c = sp_fft.next_fast_len(ir_len, real=True)
        H_m = (
            sp_fft.rfft(h_mic_static, n=n_c)[None, :]
            if h_mic_static is not None
            else sp_fft.rfft(h_mic, n=n_c, axis=-1)
        )
        H_s = (
            sp_fft.rfft(h_src_static, n=n_c)[None, :]
            if h_src_static is not None
            else sp_fft.rfft(h_src, n=n_c, axis=-1)
        )
        h_frames = sp_fft.irfft(H_m * H_s, n=n_c, axis=-1)[:, :ir_len]
    else:
        h_frames = h_mic if h_mic is not None else h_src
        assert h_frames is not None
        ir_len = h_frames.shape[1]

    # Canonical UNCLAMPED frame starts matching C++ vdl_render so short signals
    # (n_out < duration * fs) preserve exact physical crossfade timing.
    starts_raw = [0]
    for j in range(1, n_frames):
        starts_raw.append(max(0, int(math.ceil(float(j) * hop_samples))))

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
        span = out_hi - out_lo
        if span > max_span:
            max_span = span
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
            nb = len(batch)
            x_mat = np.zeros((nb, n_fft), dtype=np.float64)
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
                span = out_hi - out_lo
                y_val = y_mat[bi, ir_len - 1 : ir_len - 1 + span]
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
        span = n_out - s_prev_raw
        y_val = y_conv[offset : offset + span]
        b_in_full = s_last_raw - s_prev_raw
        s_last = min(n_out, s_last_raw)
        n_in = max(0, s_last - s_prev_raw)
        if n_in > 0 and b_in_full > 0:
            out_buf[s_prev_raw:s_last] += _get_fade(b_in_full, n_in) * y_val[:n_in]
        if s_last < n_out:
            out_buf[s_last:n_out] += y_val[n_in:]


def _render_rt_anchors(
    sig: np.ndarray,
    rx: int,
    tx: int,
    rt_data: _DynamicRTData,
    fs: float,
    out_buf: np.ndarray,
) -> None:
    """
    Render coarse-anchor late diffuse RT RIRs for one ``(rx, tx)`` channel pair
    with equal-power (cos / sin) output crossfading, accumulating into ``out_buf``.
    """
    n_out = out_buf.shape[0]
    n_anchors = len(rt_data.anchor_rirs)
    if n_anchors == 0 or n_out == 0 or sig.size == 0:
        return

    if n_anchors == 1:
        h0 = rt_data.anchor_rirs[0][rx, tx]
        if h0.size == 0 or not np.any(h0 != 0.0):
            return
        conv = fftconvolve(sig, h0)
        n_copy = min(n_out, conv.shape[0])
        out_buf[:n_copy] += conv[:n_copy]
        return

    # Keep UNCLAMPED anchor sample timestamps so short signals (n_out < duration * fs)
    # follow the true trajectory timing instead of compressing crossfades to n_out.
    s_a_raw = [max(0, int(round(float(t_a) * fs))) for t_a in rt_data.anchor_times]
    s_a_raw[0] = 0

    # Collapse consecutive identical-pose anchors (stationary holds sharing the
    # same RIR tensor) into unique runs `(rir_tensor, s_hold_lo, s_hold_hi)` so
    # holds stay at constant weight 1.0 with a single FFT and zero +3 dB boost.
    runs: List[Tuple[np.ndarray, int, int]] = []
    for a in range(n_anchors):
        arr = rt_data.anchor_rirs[a]
        s_curr = s_a_raw[a]
        if runs and runs[-1][0] is arr:
            runs[-1] = (runs[-1][0], runs[-1][1], s_curr)
        else:
            runs.append((arr, s_curr, s_curr))

    n_runs = len(runs)
    if n_runs == 1:
        h0 = runs[0][0][rx, tx]
        if h0.size == 0 or not np.any(h0 != 0.0):
            return
        conv = fftconvolve(sig, h0)
        n_copy = min(n_out, conv.shape[0])
        out_buf[:n_copy] += conv[:n_copy]
        return

    for u in range(n_runs):
        arr_u, s_hold_lo, s_hold_hi = runs[u]
        h_u = arr_u[rx, tx]
        if h_u.size == 0 or not np.any(h_u != 0.0):
            continue
        out_lo = 0 if u == 0 else runs[u - 1][2]
        if out_lo >= n_out:
            continue
        out_hi = min(n_out, runs[u + 1][1]) if (u + 1 < n_runs) else n_out
        if out_lo >= out_hi:
            continue

        sig_end = min(sig.shape[0], out_hi)
        if sig_end == 0 or not np.any(sig[:sig_end] != 0.0):
            continue
        conv = fftconvolve(sig[:sig_end], h_u)
        avail_hi = min(out_hi, conv.shape[0])
        if avail_hi <= out_lo:
            continue

        # 1. Left equal-power fade-in over [prev_hold_hi, min(s_hold_lo, avail_hi))
        #    using unclamped span `b_in_full = s_hold_lo - prev_hold_hi`.
        if u > 0:
            s_prev_end = runs[u - 1][2]
            b_in_full = s_hold_lo - s_prev_end
            hi_in = min(s_hold_lo, avail_hi)
            if b_in_full > 0 and hi_in > s_prev_end:
                n_seg = hi_in - s_prev_end
                alpha = np.arange(n_seg, dtype=np.float64) / float(b_in_full)
                out_buf[s_prev_end:hi_in] += (
                    np.sin(0.5 * math.pi * alpha) * conv[s_prev_end:hi_in]
                )

        # 2. Constant 1.0 hold over any stationary interval [s_hold_lo, s_hold_hi).
        if s_hold_hi > s_hold_lo and avail_hi > s_hold_lo:
            hi_hold = min(s_hold_hi, avail_hi)
            if hi_hold > s_hold_lo:
                out_buf[s_hold_lo:hi_hold] += conv[s_hold_lo:hi_hold]

        # 3. Right equal-power fade-out over [s_hold_hi, min(next_hold_lo, avail_hi))
        #    using unclamped span `b_out_full = next_hold_lo - s_hold_hi`,
        #    or constant 1.0 hold through ring-out for the final run.
        if avail_hi > s_hold_hi:
            if u + 1 < n_runs:
                s_next_start = runs[u + 1][1]
                b_out_full = s_next_start - s_hold_hi
                hi_out = min(s_next_start, avail_hi)
                if b_out_full > 0 and hi_out > s_hold_hi:
                    n_seg = hi_out - s_hold_hi
                    alpha = np.arange(n_seg, dtype=np.float64) / float(b_out_full)
                    out_buf[s_hold_hi:hi_out] += (
                        np.cos(0.5 * math.pi * alpha) * conv[s_hold_hi:hi_out]
                    )
            else:
                out_buf[s_hold_hi:avail_hi] += conv[s_hold_hi:avail_hi]


@dataclass(frozen=True)
class _DynamicISMPair:
    """Precomputed time-varying ISM paths for one ``(rx_ch, tx_ch)`` pair."""

    # Fractional delays in samples (propagation + measured onset delays), shape (n_paths, n_frames), float64
    delays_samples: np.ndarray
    # Scalar amplitude (1/d * vis * dir_gains * scalar_wall_att), shape (n_paths, n_frames), float64
    gains: np.ndarray
    # Index mapping each path to a unique LTI filter row in `path_filters` (int32, shape (n_paths,))
    filter_indices: np.ndarray
    # Optional unique per-path FIR filters of shape (n_unique_filters, filter_len), or None (flat/unity)
    path_filters: Optional[np.ndarray]
    # Linear-phase trim offset (0 for min_phase or single-band; n_fft // 2 for linear-phase multiband)
    filter_trim_offset: int
    # Maximum delay in samples across all active frames (for output tail length calculation)
    max_delay_samples: float
    # Optional time-varying minimum-phase receiver IR directivity track (e.g. SOFA HRTF)
    mic_ir_track: Optional[_DynamicIRTrack] = None
    # Optional time-varying minimum-phase source IR directivity track
    src_ir_track: Optional[_DynamicIRTrack] = None


class DynamicResult:
    """
    Signal-independent result of a dynamic (moving source / moving receiver)
    3D acoustic simulation.

    Holds precomputed time-varying ISM propagation tracks (delays, amplitudes,
    occlusion gates, directivity gains, and per-path wall/air-absorption
    filters) and renders arbitrary source waveforms via the C++ Variable Delay
    Line (VDL) engine.

    Use :py:meth:`convolve` to obtain per-source microphone premix signals or
    :py:meth:`render` to mix sources and optionally add background
    :py:class:`Noise`.
    """

    def __init__(
        self,
        *,
        fs: Union[int, float],
        duration: float,
        control_times: np.ndarray,
        hop_samples: float,
        dynamic_config: DynamicConfig,
        ism_pairs: List[List[_DynamicISMPair]],
        mic_channel_counts: Tuple[int, ...],
        source_channel_counts: Tuple[int, ...],
        speed_of_sound: float,
        hpf_sos: Optional[np.ndarray] = None,
        static_mic_positions: Optional[np.ndarray] = None,
        has_directional_mics: bool = False,
        has_moving_mics: bool = False,
        num_threads: int = 1,
        rt_data: Optional[_DynamicRTData] = None,
    ):
        self._fs: Union[int, float] = fs
        self._duration: float = float(duration)
        ct = np.array(control_times, dtype=np.float64, order="C", copy=True)
        ct.setflags(write=False)
        self._control_times: np.ndarray = ct
        self._hop_samples: float = float(hop_samples)
        self._dynamic_config: DynamicConfig = dynamic_config
        self._ism_pairs: List[List[_DynamicISMPair]] = ism_pairs
        n_rx = len(ism_pairs)
        n_tx = len(ism_pairs[0]) if n_rx > 0 else 0
        self._mic_channel_counts = _validate_channel_counts(
            "mic_channel_counts", mic_channel_counts, n_rx
        )
        self._source_channel_counts = _validate_channel_counts(
            "source_channel_counts", source_channel_counts, n_tx
        )
        self._speed_of_sound: float = float(speed_of_sound)
        self._hpf_sos: Optional[np.ndarray] = (
            None if hpf_sos is None else np.ascontiguousarray(hpf_sos, dtype=np.float64)
        )
        self._static_mic_positions: Optional[np.ndarray] = (
            None
            if static_mic_positions is None
            else np.array(static_mic_positions, dtype=np.float64, order="C", copy=True)
        )
        if self._static_mic_positions is not None:
            self._static_mic_positions.setflags(write=False)
        self._has_directional_mics: bool = bool(has_directional_mics)
        self._has_moving_mics: bool = bool(has_moving_mics)
        self._num_threads: int = max(1, int(num_threads))
        self._rt_data: Optional[_DynamicRTData] = rt_data

    @property
    def fs(self) -> Union[int, float]:
        """Sampling frequency in Hz."""
        return self._fs

    @property
    def duration(self) -> float:
        """Active trajectory duration in seconds."""
        return self._duration

    @property
    def control_times(self) -> np.ndarray:
        """Control-rate timestamps ``(n_frames,)`` in seconds."""
        return self._control_times

    @property
    def dynamic_config(self) -> DynamicConfig:
        """Dynamic simulation configuration used to compute this result."""
        return self._dynamic_config

    @property
    def n_mics(self) -> int:
        """Total number of receiver channels."""
        return len(self._ism_pairs)

    @property
    def n_sources(self) -> int:
        """Total number of source channels."""
        return len(self._ism_pairs[0]) if self._ism_pairs else 0

    @property
    def mic_channel_counts(self) -> Tuple[int, ...]:
        """Number of co-located channels for each input :py:class:`Microphone`."""
        return self._mic_channel_counts

    @property
    def source_channel_counts(self) -> Tuple[int, ...]:
        """Number of co-located channels for each input :py:class:`Source`."""
        return self._source_channel_counts

    @property
    def speed_of_sound(self) -> float:
        """Speed of sound in m/s."""
        return self._speed_of_sound

    @property
    def mic_positions(self) -> Optional[np.ndarray]:
        """Read-only ``(n_mics, 3)`` static microphone positions, or ``None`` if moving."""
        return self._static_mic_positions

    @property
    def has_directional_mics(self) -> bool:
        """Whether any receiver channel has a non-omnidirectional directivity."""
        return self._has_directional_mics

    @property
    def rt_anchor_times(self) -> Optional[np.ndarray]:
        """Read-only coarse RT anchor timestamps in seconds, or ``None`` if RT disabled."""
        return None if self._rt_data is None else self._rt_data.anchor_times

    def mic_channel_slice(self, mic_idx: int) -> slice:
        """Return channel slice for input :py:class:`Microphone` ``mic_idx``."""
        idx = _check_index("mic_idx", mic_idx, len(self._mic_channel_counts))
        start = sum(self._mic_channel_counts[:idx])
        return slice(start, start + self._mic_channel_counts[idx])

    def source_channel_slice(self, source_idx: int) -> slice:
        """Return channel slice for input :py:class:`Source` ``source_idx``."""
        idx = _check_index("source_idx", source_idx, len(self._source_channel_counts))
        start = sum(self._source_channel_counts[:idx])
        return slice(start, start + self._source_channel_counts[idx])

    def _compute_output_length(self, max_active_samples: int) -> int:
        if max_active_samples == 0:
            return 0
        max_delay = 0.0
        max_filter_tail = 0
        has_ism_paths = False
        for rx_row in self._ism_pairs:
            for pair in rx_row:
                if pair.delays_samples.shape[0] > 0:
                    has_ism_paths = True
                if pair.max_delay_samples > max_delay:
                    max_delay = pair.max_delay_samples
                tail = 0
                if pair.path_filters is not None:
                    tail += pair.path_filters.shape[1] - pair.filter_trim_offset - 1
                if pair.mic_ir_track is not None:
                    tail += pair.mic_ir_track.h_min_table.shape[1] - 1
                if pair.src_ir_track is not None:
                    tail += pair.src_ir_track.h_min_table.shape[1] - 1
                if tail > max_filter_tail:
                    max_filter_tail = tail
        vdl_margin = self._dynamic_config.vdl_taps // 2 + 2 if has_ism_paths else 0
        n_ism = int(
            max_active_samples + math.ceil(max_delay) + max_filter_tail + vdl_margin
        )
        n_rt = 0
        if self._rt_data is not None and self._rt_data.anchor_rirs:
            max_rt_len = max(r.shape[2] for r in self._rt_data.anchor_rirs)
            if max_rt_len > 0:
                n_rt = int(max_active_samples + max_rt_len - 1)
        return max(n_ism, n_rt)

    def convolve(
        self,
        signals,
        *,
        delays=None,
        num_threads: Optional[int] = None,
    ) -> np.ndarray:
        """
        Render per-source microphone signals (premix) through the time-varying
        acoustic propagation engine.

        Parameters
        ----------
        signals : ndarray or sequence of 1D ndarrays
            Dry source waveforms (one 1D array per source channel).
        delays : float or sequence of float, optional
            Per-source onset delays in seconds (default: ``0.0``).
        num_threads : int, optional
            Override worker thread count for VDL rendering.

        Returns
        -------
        premix : ndarray, shape ``(n_sources, n_mics, n_samples)``, dtype float64
            Time-varying microphone signals for each ``(source_ch, mic_ch)`` pair,
            matching :py:meth:`RIRResult.convolve`.
        """
        n_rx = self.n_mics
        n_tx = self.n_sources
        n_threads = _validate_num_threads(num_threads, self._num_threads)
        sig_list, delay_samples, max_active = _normalize_render_signals(
            signals, n_tx, delays, float(self._fs), self._duration
        )
        n_out = self._compute_output_length(max_active)
        if n_out == 0:
            return np.zeros((n_tx, n_rx, 0), dtype=np.float64)

        # Pad each active source signal with its onset delay into a clean 1D array.
        padded_sigs: List[Optional[np.ndarray]] = []
        for sig, d_samp in zip(sig_list, delay_samples):
            if sig is None:
                padded_sigs.append(None)
            elif d_samp == 0:
                padded_sigs.append(np.ascontiguousarray(sig, dtype=np.float64))
            else:
                buf = np.zeros(d_samp + sig.shape[0], dtype=np.float64)
                buf[d_samp:] = sig
                padded_sigs.append(buf)

        premix = np.zeros((n_tx, n_rx, n_out), dtype=np.float64)
        pairs = [(rx, tx) for rx in range(n_rx) for tx in range(n_tx)]
        n_pairs = len(pairs)
        pair_workers = min(n_threads, n_pairs) if (n_threads > 1 and n_pairs > 1) else 1
        inner_threads = (
            max(1, n_threads // pair_workers) if pair_workers > 1 else n_threads
        )
        vdl_taps = self._dynamic_config.vdl_taps
        lut_phases = self._dynamic_config.vdl_lut_phases
        filter_chunk_size = 16

        def _render_pair(pair_idx: int):
            rx, tx = pairs[pair_idx]
            pair = self._ism_pairs[rx][tx]
            sig = padded_sigs[tx]
            if sig is None or sig.size == 0:
                return

            out_buf = premix[tx, rx]
            n_paths = pair.delays_samples.shape[0]
            has_ir_dir = pair.mic_ir_track is not None or pair.src_ir_track is not None

            if n_paths > 0:
                if not has_ir_dir:
                    if pair.path_filters is None:
                        sig_bank = sig[None, :]
                        libroom.vdl_render(
                            sig_bank,
                            pair.filter_indices,
                            pair.delays_samples,
                            pair.gains,
                            self._hop_samples,
                            out_buf,
                            vdl_taps,
                            lut_phases,
                            inner_threads,
                        )
                    else:
                        n_filt, f_len = pair.path_filters.shape
                        trim = pair.filter_trim_offset
                        # Keep full convolution (including linear-phase pre-ringing before
                        # `trim`) and shift VDL delays by `-trim` so pre-ringing lands at
                        # causal output times `d - trim >= 0`, matching static compute_ism_rir.
                        filt_len = sig.shape[0] + f_len - 1
                        if n_filt <= filter_chunk_size:
                            sig_bank = np.empty((n_filt, filt_len), dtype=np.float64)
                            for f_idx in range(n_filt):
                                sig_bank[f_idx] = fftconvolve(
                                    sig, pair.path_filters[f_idx]
                                )
                            eff_del = (
                                pair.delays_samples
                                if trim == 0
                                else np.ascontiguousarray(
                                    pair.delays_samples - float(trim), dtype=np.float64
                                )
                            )
                            libroom.vdl_render(
                                sig_bank,
                                pair.filter_indices,
                                eff_del,
                                pair.gains,
                                self._hop_samples,
                                out_buf,
                                vdl_taps,
                                lut_phases,
                                inner_threads,
                            )
                        else:
                            # Process filters in bounded chunks to keep scratch RAM low
                            # for high-order multiband / air-absorption scenes.
                            for f0 in range(0, n_filt, filter_chunk_size):
                                f1 = min(f0 + filter_chunk_size, n_filt)
                                mask = (pair.filter_indices >= f0) & (
                                    pair.filter_indices < f1
                                )
                                if not np.any(mask):
                                    continue
                                sub_idx = np.ascontiguousarray(
                                    pair.filter_indices[mask] - f0, dtype=np.int32
                                )
                                sub_del = np.ascontiguousarray(
                                    pair.delays_samples[mask] - float(trim),
                                    dtype=np.float64,
                                )
                                sub_gain = np.ascontiguousarray(
                                    pair.gains[mask], dtype=np.float64
                                )
                                sig_bank = np.empty(
                                    (f1 - f0, filt_len), dtype=np.float64
                                )
                                for local_f, f_idx in enumerate(range(f0, f1)):
                                    sig_bank[local_f] = fftconvolve(
                                        sig, pair.path_filters[f_idx]
                                    )
                                libroom.vdl_render(
                                    sig_bank,
                                    sub_idx,
                                    sub_del,
                                    sub_gain,
                                    self._hop_samples,
                                    out_buf,
                                    vdl_taps,
                                    lut_phases,
                                    inner_threads,
                                )
                else:
                    # Multi-tap MeasuredDirectivity path: per-path ITD-aligned VDL
                    # followed by phase-aligned min-phase overlap-add filtering.
                    x_p = np.empty(n_out, dtype=np.float64)
                    zero_idx = np.zeros(1, dtype=np.int32)
                    if pair.path_filters is None:
                        sig_row = sig[None, :]
                        for p in range(n_paths):
                            if not np.any(pair.gains[p] != 0.0):
                                continue
                            x_p.fill(0.0)
                            libroom.vdl_render(
                                sig_row,
                                zero_idx,
                                pair.delays_samples[p : p + 1],
                                pair.gains[p : p + 1],
                                self._hop_samples,
                                x_p,
                                vdl_taps,
                                lut_phases,
                                inner_threads,
                            )
                            if np.any(x_p != 0.0):
                                _apply_time_varying_minphase_ir(
                                    x_p,
                                    p,
                                    pair.mic_ir_track,
                                    pair.src_ir_track,
                                    self._hop_samples,
                                    out_buf,
                                )
                    else:
                        n_filt, f_len = pair.path_filters.shape
                        trim = float(pair.filter_trim_offset)
                        for f0 in range(0, n_filt, filter_chunk_size):
                            f1 = min(f0 + filter_chunk_size, n_filt)
                            p_indices = np.flatnonzero(
                                (pair.filter_indices >= f0) & (pair.filter_indices < f1)
                            )
                            if p_indices.size == 0:
                                continue
                            filt_cache: Dict[int, np.ndarray] = {}
                            for p_int in p_indices:
                                p = int(p_int)
                                if not np.any(pair.gains[p] != 0.0):
                                    continue
                                f_idx = int(pair.filter_indices[p])
                                sig_f = filt_cache.get(f_idx)
                                if sig_f is None:
                                    sig_f = fftconvolve(sig, pair.path_filters[f_idx])[
                                        None, :
                                    ]
                                    filt_cache[f_idx] = sig_f
                                x_p.fill(0.0)
                                p_del = (
                                    pair.delays_samples[p : p + 1]
                                    if trim == 0.0
                                    else np.ascontiguousarray(
                                        pair.delays_samples[p : p + 1] - trim,
                                        dtype=np.float64,
                                    )
                                )
                                libroom.vdl_render(
                                    sig_f,
                                    zero_idx,
                                    p_del,
                                    pair.gains[p : p + 1],
                                    self._hop_samples,
                                    x_p,
                                    vdl_taps,
                                    lut_phases,
                                    inner_threads,
                                )
                                if np.any(x_p != 0.0):
                                    _apply_time_varying_minphase_ir(
                                        x_p,
                                        p,
                                        pair.mic_ir_track,
                                        pair.src_ir_track,
                                        self._hop_samples,
                                        out_buf,
                                    )

            # Add equal-power crossfaded coarse-anchor late diffuse RT tail.
            if self._rt_data is not None:
                _render_rt_anchors(sig, rx, tx, self._rt_data, float(self._fs), out_buf)

            if self._hpf_sos is not None and out_buf.size > 0 and np.any(out_buf != 0):
                default_padlen = 3 * (2 * self._hpf_sos.shape[0] + 1)
                if out_buf.size > default_padlen:
                    premix[tx, rx] = sosfiltfilt(self._hpf_sos, out_buf)
                elif out_buf.size > 1:
                    premix[tx, rx] = sosfiltfilt(
                        self._hpf_sos, out_buf, padlen=out_buf.size - 1
                    )

        if pair_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=pair_workers
            ) as pool:
                list(pool.map(_render_pair, range(n_pairs)))
        else:
            for p_idx in range(n_pairs):
                _render_pair(p_idx)

        return premix

    def generate_noise(
        self,
        clean_mix: np.ndarray,
        noise: NoiseInput,
        *,
        seed: SeedLike = None,
    ) -> np.ndarray:
        """
        Generate background noise matching ``clean_mix`` using this result's
        acoustic context (``fs``, ``speed_of_sound``, ``has_directional_mics``,
        and static ``mic_positions`` when microphones are stationary).
        """
        if noise is None:
            raise TypeError(
                "`noise` must be a Noise instance or sequence of Noise instances (got None)."
            )
        raw_mix = np.asarray(clean_mix)
        if np.iscomplexobj(raw_mix):
            raise TypeError(
                "`clean_mix` must be a real-valued array (got complex dtype)."
            )
        mix_arr = raw_mix.astype(np.float64, copy=False)
        if mix_arr.ndim != 2 or mix_arr.shape[0] != self.n_mics:
            raise ValueError(
                f"`clean_mix` must have shape ({self.n_mics}, n_samples) "
                f"(got {mix_arr.shape})."
            )
        if not np.all(np.isfinite(mix_arr)):
            raise ValueError("`clean_mix` must contain only finite values.")
        noises = _normalize_noises(noise)
        total = np.zeros(mix_arr.shape, dtype=np.float64)
        if not noises:
            return total

        rng = _resolve_rng(seed)
        for noz in noises:
            if self._has_moving_mics and isinstance(noz, DiffuseNoise):
                raise NotImplementedError(
                    "DiffuseNoise requires static microphone positions and is not "
                    "supported with moving microphones."
                )
            total += noz.generate(
                mix_arr,
                mic_positions=self._static_mic_positions,
                fs=float(self._fs),
                speed_of_sound=self._speed_of_sound,
                has_directional_mics=self._has_directional_mics,
                seed=rng,
            )
        return total

    def add_noise(
        self,
        clean_mix: np.ndarray,
        noise: Optional[NoiseInput],
        *,
        seed: SeedLike = None,
        return_noise: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Add background noise to a clean microphone mix."""
        raw_mix = np.asarray(clean_mix)
        if np.iscomplexobj(raw_mix):
            raise TypeError(
                "`clean_mix` must be a real-valued array (got complex dtype)."
            )
        mix_arr = raw_mix.astype(np.float64, copy=False)
        if mix_arr.ndim != 2 or mix_arr.shape[0] != self.n_mics:
            raise ValueError(
                f"`clean_mix` must have shape ({self.n_mics}, n_samples) "
                f"(got {mix_arr.shape})."
            )
        if not np.all(np.isfinite(mix_arr)):
            raise ValueError("`clean_mix` must contain only finite values.")
        noises = _normalize_noises(noise)
        if not noises:
            if return_noise:
                return mix_arr.copy(), None
            return mix_arr.copy()

        noise_arr = self.generate_noise(mix_arr, noises, seed=seed)
        noisy_mix = mix_arr + noise_arr
        if return_noise:
            return noisy_mix, noise_arr
        return noisy_mix

    def render(
        self,
        signals,
        *,
        delays=None,
        noise: Optional[NoiseInput] = None,
        seed: SeedLike = None,
        return_details: bool = False,
        num_threads: Optional[int] = None,
    ) -> Union[np.ndarray, RenderResult]:
        """
        Render dynamic microphone signals by streaming ``signals`` through the
        time-varying acoustic scene, summing across sources, and optionally
        adding background ``noise``.

        Parameters
        ----------
        signals : ndarray or sequence of 1D ndarrays
            Dry source waveforms.
        delays : float or sequence of float, optional
            Per-source onset delays in seconds.
        noise : Noise or sequence of Noise, optional
            Optional :py:class:`Noise` model(s) (e.g. :py:class:`WhiteNoise`,
            :py:class:`ColoredNoise`, or :py:class:`DiffuseNoise` for static mics).
        seed : SeedLike, optional
            RNG seed for noise generation.
        return_details : bool, optional
            If ``True``, return a :py:class:`RenderResult` containing ``mix``,
            ``clean_mix``, ``premix``, and ``noise``.
        num_threads : int, optional
            Override worker thread count for VDL rendering.

        Returns
        -------
        ndarray or RenderResult
        """
        # Validate noise inputs up front before spending time on VDL rendering.
        noises = _normalize_noises(noise)
        if self._has_moving_mics:
            for noz in noises:
                if isinstance(noz, DiffuseNoise):
                    raise NotImplementedError(
                        "DiffuseNoise requires static microphone positions and is not "
                        "supported with moving microphones."
                    )

        premix = self.convolve(signals, delays=delays, num_threads=num_threads)
        clean_mix = np.sum(premix, axis=0)
        if not noises:
            if return_details:
                return RenderResult(
                    mix=clean_mix.copy(),
                    clean_mix=clean_mix,
                    premix=premix,
                    noise=None,
                )
            return clean_mix

        noise_arr = self.generate_noise(clean_mix, noises, seed=seed)
        mix = clean_mix + noise_arr
        if return_details:
            return RenderResult(
                mix=mix,
                clean_mix=clean_mix,
                premix=premix,
                noise=noise_arr,
            )
        return mix


# ---- Dynamic ISM path tracking helpers ----


def _shoebox_lattice_paths(
    room_size: np.ndarray,
    wall_transmission: np.ndarray,
    wall_scatter: np.ndarray,
    max_order: int,
    is_hybrid: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build all 3D ShoeBox reflection lattice transforms up to ``max_order``.

    Returns
    -------
    H : ndarray, shape (n_paths, 3, 3), float64
        Diagonal parity reflection matrices.
    b : ndarray, shape (n_paths, 3), float64
        Translation offsets such that ``img = H @ src + b``.
    att : ndarray, shape (n_paths, n_bands), float64
        Cumulative wall reflection amplitude attenuation per band.
    signs : ndarray, shape (n_paths, 3), float64
        Axis parity signs for source departure direction mirroring
        (``+1`` for odd reflections, ``-1`` for even reflections, matching
        ``Geometry::image_source_shoebox``).
    """
    n_bands = wall_transmission.shape[0]
    eff_trans = wall_transmission.astype(np.float64).copy()
    if is_hybrid:
        eff_trans *= np.sqrt(np.maximum(0.0, 1.0 - wall_scatter.astype(np.float64)))

    # Wall order in ShoeBoxGeometry: 0=west(x=0), 1=east(x=Lx), 2=south(y=0),
    # 3=north(y=Ly), 4=floor(z=0), 5=ceiling(z=Lz).
    H_list = []
    b_list = []
    att_list = []
    sign_list = []

    for pz in range(-max_order, max_order + 1):
        az = abs(pz)
        y_max = max_order - az
        for py in range(-y_max, y_max + 1):
            ay = abs(py)
            x_max = y_max - ay
            for px in range(-x_max, x_max + 1):
                p_vec = (px, py, pz)
                h_diag = np.empty(3, dtype=np.float64)
                b_vec = np.empty(3, dtype=np.float64)
                s_vec = np.empty(3, dtype=np.float64)
                att_vec = np.ones(n_bands, dtype=np.float64)

                for d, p in enumerate(p_vec):
                    L = float(room_size[d])
                    odd = (abs(p) & 1) != 0
                    h_diag[d] = -1.0 if odd else 1.0
                    b_vec[d] = p * L + (L if odd else 0.0)
                    s_vec[d] = 1.0 if odd else -1.0

                    if p > 0:
                        p1 = p // 2  # hits on low wall (2*d)
                        p2 = (p + 1) // 2  # hits on high wall (2*d + 1)
                    elif p < 0:
                        ap = -p
                        p1 = (ap + 1) // 2  # hits on low wall (2*d)
                        p2 = ap // 2  # hits on high wall (2*d + 1)
                    else:
                        p1 = 0
                        p2 = 0
                    if p1 > 0:
                        att_vec *= eff_trans[:, 2 * d] ** p1
                    if p2 > 0:
                        att_vec *= eff_trans[:, 2 * d + 1] ** p2

                H_list.append(np.diag(h_diag))
                b_list.append(b_vec)
                att_list.append(att_vec)
                sign_list.append(s_vec)

    return (
        np.stack(H_list, axis=0),
        np.stack(b_list, axis=0),
        np.stack(att_list, axis=0),
        np.stack(sign_list, axis=0),
    )


def _wall_sequence_affine_and_att(
    wall_origins: np.ndarray,
    wall_normals: np.ndarray,
    wall_eff_trans: np.ndarray,
    seq: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute affine mirror ``(H, b)`` and band attenuation for a wall sequence."""
    H = np.eye(3, dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    att = np.ones(wall_eff_trans.shape[1], dtype=np.float64)
    for wi in seq:
        n = wall_normals[wi]
        o = wall_origins[wi]
        Hw = np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)
        bw = 2.0 * float(np.dot(o, n)) * n
        H = Hw @ H
        b = Hw @ b + bw
        att *= wall_eff_trans[wi]
    return H, b, att


def _solve_retarded_positions(
    src: Source,
    mic_pos_ctrl: np.ndarray,
    t_ctrl: np.ndarray,
    H: np.ndarray,
    b: np.ndarray,
    c: float,
    retarded_iters: int,
    max_time: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve retarded emission times ``f(t_e) = t_e - t_ctrl + ||mic(t_ctrl) - (H @ src(t_e) + b)|| / c = 0``
    via Newton-Raphson using ``Trajectory.velocity_at`` (converges in 1 step for
    linear motion and quadratically for curved subsonic motion).

    Returns
    -------
    t_emit : ndarray, shape (n_paths, n_frames)
    src_pos_emit : ndarray, shape (n_paths, n_frames, 3)
    img_pos_emit : ndarray, shape (n_paths, n_frames, 3)
    dist : ndarray, shape (n_paths, n_frames)
    """
    n_paths = H.shape[0]
    n_frames = t_ctrl.shape[0]

    if not src.is_moving:
        s0 = np.asarray(src.position, dtype=np.float64)
        img0 = np.einsum("pij,j->pi", H, s0) + b  # (n_paths, 3)
        diff = img0[:, None, :] - mic_pos_ctrl[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        t_emit = t_ctrl[None, :] - dist / c
        src_pos_emit = np.broadcast_to(s0[None, None, :], (n_paths, n_frames, 3))
        img_pos_emit = np.broadcast_to(img0[:, None, :], (n_paths, n_frames, 3))
        return t_emit, src_pos_emit, img_pos_emit, dist

    traj = src.position
    assert isinstance(traj, Trajectory)
    t_min = traj.t_start
    t_max = traj.t_end if max_time is None else min(traj.t_end, max_time)
    t_max = max(t_min, t_max)
    t_e = np.broadcast_to(t_ctrl[None, :], (n_paths, n_frames)).copy()

    n_iters = max(0, int(retarded_iters))
    for _ in range(n_iters):
        t_q = np.clip(t_e, t_min, t_max)
        s_pos = traj.position_at(t_q)  # (n_paths, n_frames, 3)
        img_pos = np.einsum("pij,pfj->pfi", H, s_pos) + b[:, None, :]
        diff = img_pos - mic_pos_ctrl[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)

        # f(t_e) = t_e - t_ctrl + dist / c
        # f'(t_e) = 1 + (diff . (H @ v_s)) / (c * dist) for interior t_e in [t_min, t_max]
        f_val = t_e - t_ctrl[None, :] + dist / c
        in_span = (t_e >= t_min) & (t_e <= t_max)
        if np.any(in_span):
            v_s = np.where(in_span[..., None], traj.velocity_at(t_q), 0.0)
            v_img = np.einsum("pij,pfj->pfi", H, v_s)
            dot = np.sum(diff * v_img, axis=-1)
            safe_d = np.where(dist > 1e-12, dist, 1.0)
            df = 1.0 + np.where(dist > 1e-12, dot / (c * safe_d), 0.0)
            # Guard derivative > 0 (guaranteed strictly positive for subsonic ||v_s|| < c).
            df = np.maximum(df, 1e-3)
            t_e = t_e - f_val / df
        else:
            t_e = t_ctrl[None, :] - dist / c

    t_q = np.clip(t_e, t_min, t_max)
    s_pos = traj.position_at(t_q)
    img_pos = np.einsum("pij,pfj->pfi", H, s_pos) + b[:, None, :]
    dist = np.linalg.norm(img_pos - mic_pos_ctrl[None, :, :], axis=-1)
    return t_e, s_pos, img_pos, dist


def _build_path_filters(
    band_att: np.ndarray,
    dist_ref: np.ndarray,
    n_bands: int,
    air_abs_coeffs: Optional[np.ndarray],
    octave_bands,
    min_phase: bool,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], int]:
    """
    Build deduplicated per-path LTI wall + air-absorption FIR filters (or
    scalar gains for single-band rooms without air absorption).

    Returns
    -------
    scalar_att : ndarray, shape (n_paths,), float64
        Scalar attenuation factor folded directly into VDL gains (all ones when
        attenuation is baked into ``path_filters``).
    filter_indices : ndarray, shape (n_paths,), int32
    path_filters : ndarray or None, shape (n_unique, filter_len), float64
    trim_offset : int
    """
    n_paths = band_att.shape[0]
    if n_paths == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            None,
            0,
        )

    if n_bands == 1 and air_abs_coeffs is None:
        return (
            np.ascontiguousarray(band_att[:, 0], dtype=np.float64),
            np.zeros(n_paths, dtype=np.int32),
            None,
            0,
        )

    # Multi-band wall absorption and/or frequency-dependent air absorption
    if n_bands == 1 and air_abs_coeffs is not None:
        eff_att = np.broadcast_to(band_att, (n_paths, air_abs_coeffs.shape[0])).copy()
    else:
        eff_att = band_att.astype(np.float64).copy()

    if air_abs_coeffs is not None:
        eff_att *= np.exp(-0.5 * dist_ref[:, None] * air_abs_coeffs[None, :])

    # Deduplicate identical band-attenuation vectors (rounded to 1e-7 for safe
    # sharing across symmetric walls / identical reflection counts).
    key_map: Dict[Tuple[float, ...], int] = {}
    unique_atts: List[np.ndarray] = []
    filt_indices = np.empty(n_paths, dtype=np.int32)
    for p in range(n_paths):
        key = tuple(np.round(eff_att[p], 7).tolist())
        idx = key_map.get(key)
        if idx is None:
            idx = len(unique_atts)
            key_map[key] = idx
            unique_atts.append(eff_att[p])
        filt_indices[p] = idx

    unique_arr = np.stack(unique_atts, axis=0)  # (n_unique, n_bands)
    path_filters = np.ascontiguousarray(
        octave_bands.synthesis(unique_arr, min_phase=min_phase), dtype=np.float64
    )
    trim_offset = 0 if min_phase else (octave_bands.n_fft // 2)
    return np.ones(n_paths, dtype=np.float64), filt_indices, path_filters, trim_offset


def _discover_general_wall_sequences(
    cpp_geometry: libroom.Geometry,
    src: Source,
    mic: Microphone,
    t_ctrl: np.ndarray,
    duration: float,
    c: float,
    max_order: int,
    is_hybrid: bool,
    num_threads: int,
) -> List[Tuple[int, ...]]:
    """
    Discover the union of unique reflection wall sequences visible at any point
    along the source/microphone trajectories in a general/non-convex 3D room.
    """
    seen: Dict[Tuple[int, ...], None] = {(): None}  # Always include order-0 direct path
    if max_order == 0:
        return [()]

    t_active = np.minimum(t_ctrl, duration)
    if not src.is_moving:
        # Single multi-mic ISM call discovers all visible wall sequences at once!
        mic_all = _eval_pos_clamped(mic, t_active, max_time=duration)
        if mic_all.shape[0] > 500:
            # Thin only very long stationary-source trajectories by 5 cm spatial step.
            sel = [0]
            last_p = mic_all[0]
            for i in range(1, mic_all.shape[0] - 1):
                if float(np.linalg.norm(mic_all[i] - last_p)) >= 0.05:
                    sel.append(i)
                    last_p = mic_all[i]
            sel.append(mic_all.shape[0] - 1)
            mic_disc = np.ascontiguousarray(mic_all[sel], dtype=np.float32)
        else:
            mic_disc = np.ascontiguousarray(mic_all, dtype=np.float32)
        src0 = np.asarray(src.position, dtype=np.float32)
        ism_res = cpp_geometry.image_source_model(
            src0, mic_disc, max_order, is_hybrid, num_threads
        )
        seq_data = np.asarray(ism_res.wall_seq_data, dtype=np.int32)
        seq_off = np.asarray(ism_res.wall_seq_offsets, dtype=np.int32)
        for idx in range(int(ism_res.n_images)):
            seq = tuple(int(w) for w in seq_data[seq_off[idx] : seq_off[idx + 1]])
            seen[seq] = None
        return list(seen.keys())

    # Moving source: sample discovery timestamps by 0.10 m spatial step (and
    # <= 0.10 s time gap) so narrow STL facets and doorways are not skipped.
    src_all = _eval_pos_clamped(src, t_active, max_time=duration)
    mic_all = _eval_pos_clamped(mic, t_active, max_time=duration)
    disc_times = {float(t_active[0]), float(t_active[-1])}
    last_s = src_all[0]
    last_m = mic_all[0]
    last_t = float(t_active[0])
    for i in range(1, t_active.shape[0] - 1):
        ti = float(t_active[i])
        ds = float(np.linalg.norm(src_all[i] - last_s))
        dm = float(np.linalg.norm(mic_all[i] - last_m))
        if ds >= 0.10 or dm >= 0.10 or (ti - last_t) >= 0.10:
            disc_times.add(ti)
            last_s = src_all[i]
            last_m = mic_all[i]
            last_t = ti
    for obj in (src, mic):
        if obj.is_moving:
            tr = obj.position
            assert isinstance(tr, Trajectory)
            for ti in tr.times:
                if t_active[0] <= ti <= duration:
                    disc_times.add(float(ti))
    t_disc = np.array(sorted(disc_times), dtype=np.float64)
    src_disc = np.ascontiguousarray(
        _eval_pos_clamped(src, t_disc, max_time=duration), dtype=np.float32
    )

    est_max_delay = (max_order + 1) * float(cpp_geometry.max_dist) / c
    if not mic.is_moving:
        mic_static = np.ascontiguousarray(
            np.asarray(mic.position, dtype=np.float32)[None, :], dtype=np.float32
        )

    for d_idx in range(t_disc.shape[0]):
        if not mic.is_moving:
            mic_batch = mic_static
        else:
            # Query mic poses over [t_d, min(duration, t_d + est_max_delay)] in
            # the same reflection-tree pass to cover retarded-time and ring-out pairings.
            t_d = float(t_disc[d_idx])
            t_hi = min(duration, t_d + est_max_delay)
            if t_hi > t_d + 1e-9:
                t_mic_q = np.linspace(t_d, t_hi, 5)
            else:
                t_mic_q = np.array([t_d], dtype=np.float64)
            mic_batch = np.ascontiguousarray(
                _eval_pos_clamped(mic, t_mic_q, max_time=duration), dtype=np.float32
            )
        ism_res = cpp_geometry.image_source_model(
            src_disc[d_idx],
            mic_batch,
            max_order,
            is_hybrid,
            num_threads,
        )
        seq_data = np.asarray(ism_res.wall_seq_data, dtype=np.int32)
        seq_off = np.asarray(ism_res.wall_seq_offsets, dtype=np.int32)
        for idx in range(int(ism_res.n_images)):
            seq = tuple(int(w) for w in seq_data[seq_off[idx] : seq_off[idx + 1]])
            seen[seq] = None

    return list(seen.keys())


def build_dynamic_ism_scene(
    *,
    geometry: RoomGeometry,
    cpp_geometry: Optional[libroom.Geometry],
    fs: Union[int, float],
    c: float,
    n_bands: int,
    octave_bands,
    air_abs_coeffs: Optional[np.ndarray],
    min_phase: bool,
    max_order: Optional[int],
    is_hybrid: bool,
    hpf_sos: Optional[np.ndarray],
    sources: Tuple[Source, ...],
    mics: Tuple[Microphone, ...],
    duration: float,
    dynamic_config: DynamicConfig,
    num_threads: int,
    rt_anchor_synth_fn=None,
) -> DynamicResult:
    """
    Precompute dynamic ISM path tracks (including spherical min-phase + ITD
    ``MeasuredDirectivity`` tracks) and optional coarse-anchor RT RIRs for all
    ``(rx_ch, tx_ch)`` channel pairs.
    """
    # Validate multi-tap IR directivities: MeasuredDirectivity is supported
    # natively (with matching fs); custom non-MeasuredDirectivity multi-tap IRs
    # without spherical min-phase decomposition raise a clear NotImplementedError.
    for label, objs in (("Source", sources), ("Microphone", mics)):
        for o_idx, obj in enumerate(objs):
            for ch_idx, d in enumerate(obj.directivities):
                if _is_multi_tap_ir(d):
                    if not isinstance(d, MeasuredDirectivity):
                        raise NotImplementedError(
                            f"{label} {o_idx} channel {ch_idx} uses custom multi-tap "
                            f"IR directivity {type(d).__name__}; only "
                            "MeasuredDirectivity is supported for multi-tap dynamic "
                            "directivities."
                        )
                    if not math.isclose(float(d.fs), float(fs), rel_tol=1e-6):
                        raise ValueError(
                            f"{label} {o_idx} channel {ch_idx} MeasuredDirectivity "
                            f"sampling rate ({d.fs} Hz) does not match Simulator fs "
                            f"({fs} Hz)."
                        )

    is_anechoic = isinstance(geometry, AnechoicGeometry)
    is_shoebox = isinstance(geometry, ShoeBoxGeometry)
    has_moving_srcs = any(s.is_moving for s in sources)
    ism_enabled = max_order is not None

    # Estimate maximum propagation delay at ring-out when any source is moving
    # so retarded emission t_e smoothly advances through [duration - tau, duration]
    # instead of freezing Doppler shift / visibility prematurely at t = duration.
    extra_tail_sec = 0.0
    if has_moving_srcs and ism_enabled:
        assert max_order is not None
        if is_anechoic:
            t_probe = np.linspace(0.0, duration, 33)
            max_d = 0.0
            for m in mics:
                m_end = _eval_pos_clamped(
                    m, np.array([duration], dtype=np.float64), max_time=duration
                )[0]
                for s in sources:
                    s_pts = _eval_pos_clamped(s, t_probe, max_time=duration)
                    d_ms = float(
                        np.max(np.linalg.norm(s_pts - m_end[None, :], axis=-1))
                    )
                    if d_ms > max_d:
                        max_d = d_ms
            extra_tail_sec = max_d / c
        elif is_shoebox:
            assert cpp_geometry is not None
            diag = float(
                np.linalg.norm(np.asarray(cpp_geometry.shoebox_size, dtype=np.float64))
            )
            extra_tail_sec = (max_order + 1) * diag / c
        else:
            assert cpp_geometry is not None
            diag = float(cpp_geometry.max_dist)
            extra_tail_sec = (max_order + 1) * diag / c

    # Align hop_samples so `duration` falls on an exact integer control frame
    # `n_active_hops` (no velocity/Doppler stretching in the final control hop).
    n_active_hops = max(1, int(math.ceil(duration * dynamic_config.update_rate)))
    dt_hop = duration / float(n_active_hops)
    hop_samples = dt_hop * float(fs)
    n_tail_hops = int(math.ceil(extra_tail_sec / dt_hop)) if extra_tail_sec > 0.0 else 0
    n_frames = n_active_hops + n_tail_hops + 1
    t_ctrl = np.arange(n_frames, dtype=np.float64) * dt_hop
    t_ctrl[n_active_hops] = duration
    t_active = np.minimum(t_ctrl, duration)
    n_unique_active = n_active_hops + 1
    active_frame_mask = np.arange(n_frames) <= n_active_hops

    # Validate moving source trajectories on the active window:
    # (a) subsonic speed check (single-valued VDL requires ||v_s|| < c), and
    # (b) full active-grid room containment (catches cubic-spline overshoot).
    t_check = t_active[:n_unique_active]
    for s_idx, src in enumerate(sources):
        if not src.is_moving:
            continue
        tr = src.position
        assert isinstance(tr, Trajectory)
        t_hi = max(tr.t_start, min(tr.t_end, duration))
        t_vel_q = np.clip(t_check, tr.t_start, t_hi)
        v_pts = tr.velocity_at(t_vel_q)
        max_speed = float(np.max(np.linalg.norm(v_pts, axis=-1))) if v_pts.size else 0.0
        if tr.interpolation == "linear" and tr.n_keyframes > 1:
            # Also check piecewise-linear segment speeds overlapping [0, duration].
            seg_dt = np.diff(tr.times)
            seg_speeds = np.linalg.norm(np.diff(tr.positions, axis=0), axis=-1) / seg_dt
            seg_mask = (tr.times[:-1] < duration) & (tr.times[1:] > 0.0)
            if np.any(seg_mask):
                max_speed = max(max_speed, float(np.max(seg_speeds[seg_mask])))
        if max_speed >= c * (1.0 - 1e-6):
            raise ValueError(
                f"Source {s_idx} reaches speed {max_speed:.2f} m/s >= speed of sound "
                f"({c:.2f} m/s); supersonic source trajectories are not supported."
            )
        if not is_anechoic:
            assert cpp_geometry is not None
            s_pts = np.ascontiguousarray(
                _eval_pos_clamped(src, t_check, max_time=duration),
                dtype=np.float32,
            )
            for f_idx in range(s_pts.shape[0]):
                if not cpp_geometry.contains(s_pts[f_idx], True):
                    raise ValueError(
                        f"Source {s_idx} trajectory leaves the room at t="
                        f"{float(t_check[f_idx]):.4f} s "
                        f"(position {s_pts[f_idx].tolist()})."
                    )

    # Flatten transducer channels while remembering parent transducer index
    tx_parent: List[int] = []
    tx_dirs: List[Optional[Directivity]] = []
    source_channel_counts: List[int] = []
    for s_idx, s in enumerate(sources):
        source_channel_counts.append(s.n_channels)
        for d in s.directivities:
            tx_parent.append(s_idx)
            tx_dirs.append(d)

    rx_parent: List[int] = []
    rx_dirs: List[Optional[Directivity]] = []
    mic_channel_counts: List[int] = []
    for m_idx, m in enumerate(mics):
        mic_channel_counts.append(m.n_channels)
        for d in m.directivities:
            rx_parent.append(m_idx)
            rx_dirs.append(d)

    n_rx = len(rx_dirs)
    n_tx = len(tx_dirs)

    # Pre-evaluate transducer positions & rotations on the control grid once per object
    # (held at final t = duration pose during ring-out, safely clamped to Trajectory bounds).
    mic_pos_by_obj = [_eval_pos_clamped(m, t_active, max_time=duration) for m in mics]
    mic_rot_by_obj = [_eval_rot_clamped(m, t_active, max_time=duration) for m in mics]
    mic_inside_by_obj: List[Optional[np.ndarray]] = []
    if is_anechoic:
        mic_inside_by_obj = [None] * len(mics)
    else:
        assert cpp_geometry is not None
        for m_pos in mic_pos_by_obj:
            pts_f32 = np.ascontiguousarray(m_pos[:n_unique_active], dtype=np.float32)
            inside = np.empty(n_frames, dtype=bool)
            for j in range(n_unique_active):
                inside[j] = cpp_geometry.contains(pts_f32[j], True)
            if n_unique_active < n_frames:
                inside[n_unique_active:] = inside[n_unique_active - 1]
            mic_inside_by_obj.append(inside)

    # Precompute geometry-wide wall arrays once (only when ISM is enabled)
    if not ism_enabled:
        ism_pairs: List[List[_DynamicISMPair]] = [
            [
                _DynamicISMPair(
                    delays_samples=np.zeros((0, n_frames), dtype=np.float64),
                    gains=np.zeros((0, n_frames), dtype=np.float64),
                    filter_indices=np.zeros(0, dtype=np.int32),
                    path_filters=None,
                    filter_trim_offset=0,
                    max_delay_samples=0.0,
                )
                for _ in range(n_tx)
            ]
            for _ in range(n_rx)
        ]
    else:
        assert max_order is not None
        if is_anechoic:
            sb_H = np.eye(3, dtype=np.float64)[None, :, :]
            sb_b = np.zeros((1, 3), dtype=np.float64)
            sb_att = np.ones((1, 1), dtype=np.float64)
            sb_signs = np.full((1, 3), -1.0, dtype=np.float64)
        elif is_shoebox:
            assert cpp_geometry is not None
            cpp_walls = cpp_geometry.walls
            wall_trans = np.column_stack(
                [
                    np.sqrt(
                        np.maximum(
                            0.0, 1.0 - np.asarray(w.absorption, dtype=np.float64)
                        )
                    )
                    for w in cpp_walls
                ]
            )
            wall_scat = np.column_stack(
                [np.asarray(w.scatter, dtype=np.float64) for w in cpp_walls]
            )
            sb_H, sb_b, sb_att, sb_signs = _shoebox_lattice_paths(
                np.asarray(cpp_geometry.shoebox_size, dtype=np.float64),
                wall_trans,
                wall_scat,
                max_order,
                is_hybrid,
            )
        else:
            assert cpp_geometry is not None
            cpp_walls = cpp_geometry.walls
            wall_origins = np.stack(
                [np.asarray(w.origin, dtype=np.float64) for w in cpp_walls], axis=0
            )
            wall_normals = np.stack(
                [np.asarray(w.normal, dtype=np.float64) for w in cpp_walls], axis=0
            )
            wall_eff_trans = np.stack(
                [
                    np.sqrt(
                        np.maximum(
                            0.0, 1.0 - np.asarray(w.absorption, dtype=np.float64)
                        )
                    )
                    * (
                        np.sqrt(
                            np.maximum(
                                0.0, 1.0 - np.asarray(w.scatter, dtype=np.float64)
                            )
                        )
                        if is_hybrid
                        else 1.0
                    )
                    for w in cpp_walls
                ],
                axis=0,
            )

        fade_frames = (
            int(round(dynamic_config.visibility_fade_time * dynamic_config.update_rate))
            if dynamic_config.visibility_fade_time > 0.0
            else 0
        )

        # Deduplicate geometric path computation per (mic_obj, src_obj) so multi-channel
        # co-located transducers (e.g. binaural HRTFs / coincident stereo / FOA) share
        # geometry, retarded-time solving, and BVH visibility queries!
        geom_cache: Dict[
            Tuple[int, int],
            Tuple[
                np.ndarray,  # delays_samples (n_paths, n_frames)
                np.ndarray,  # base_gains (n_paths, n_frames)
                np.ndarray,  # mic_arrive_dirs (n_paths, n_frames, 3)
                np.ndarray,  # src_depart_dirs (n_paths, n_frames, 3)
                Optional[np.ndarray],  # src_rot_emit
                np.ndarray,  # filter_indices (n_paths,)
                Optional[np.ndarray],  # path_filters
                int,  # trim_offset
                float,  # max_delay_samples
            ],
        ] = {}

        for m_idx, mic in enumerate(mics):
            mic_pos = mic_pos_by_obj[m_idx]
            mic_inside = mic_inside_by_obj[m_idx]
            for s_idx, src in enumerate(sources):
                src_needs_rot = any(d is not None for d in src.directivities)
                if is_anechoic or is_shoebox:
                    if mic_inside is not None and not np.any(mic_inside):
                        geom_cache[(m_idx, s_idx)] = (
                            np.zeros((0, n_frames), dtype=np.float64),
                            np.zeros((0, n_frames), dtype=np.float64),
                            np.zeros((0, n_frames, 3), dtype=np.float64),
                            np.zeros((0, n_frames, 3), dtype=np.float64),
                            None,
                            np.zeros(0, dtype=np.int32),
                            None,
                            0,
                            0.0,
                        )
                        continue
                    H, b, band_att, signs = sb_H, sb_b, sb_att, sb_signs
                    t_emit, s_pos, img_pos, dist = _solve_retarded_positions(
                        src,
                        mic_pos,
                        t_ctrl,
                        H,
                        b,
                        c,
                        dynamic_config.retarded_time_iters,
                        max_time=duration,
                    )
                    safe_d = np.maximum(dist, 1e-6)
                    mic_vec = img_pos - mic_pos[None, :, :]
                    mic_dirs = mic_vec / safe_d[:, :, None]
                    src_dirs = (mic_vec * signs[:, None, :]) / safe_d[:, :, None]
                    if mic_inside is None or np.all(mic_inside):
                        vis_raw: Optional[np.ndarray] = None
                        vis_smooth = np.ones_like(dist, dtype=np.float64)
                    else:
                        vis_raw = np.broadcast_to(mic_inside[None, :], dist.shape)
                        vis_smooth = _raised_cosine_smooth(vis_raw, fade_frames)
                else:
                    assert cpp_geometry is not None
                    seqs = _discover_general_wall_sequences(
                        cpp_geometry,
                        src,
                        mic,
                        t_ctrl,
                        duration,
                        c,
                        max_order,
                        is_hybrid,
                        num_threads,
                    )
                    H_l, b_l, att_l = [], [], []
                    seq_flat: List[int] = []
                    seq_off: List[int] = [0]
                    for seq in seqs:
                        Hs, bs, atts = _wall_sequence_affine_and_att(
                            wall_origins, wall_normals, wall_eff_trans, seq
                        )
                        H_l.append(Hs)
                        b_l.append(bs)
                        att_l.append(atts)
                        seq_flat.extend(seq)
                        seq_off.append(len(seq_flat))

                    H = np.stack(H_l, axis=0)
                    b = np.stack(b_l, axis=0)
                    band_att = np.stack(att_l, axis=0)
                    t_emit, s_pos, img_pos, dist = _solve_retarded_positions(
                        src,
                        mic_pos,
                        t_ctrl,
                        H,
                        b,
                        c,
                        dynamic_config.retarded_time_iters,
                        max_time=duration,
                    )
                    n_p = H.shape[0]
                    if src.is_moving:
                        src_pos_f32 = np.ascontiguousarray(
                            s_pos.reshape(n_p * n_frames, 3), dtype=np.float32
                        )
                    else:
                        src_pos_f32 = np.ascontiguousarray(
                            np.broadcast_to(
                                np.asarray(src.position, dtype=np.float32)[None, :],
                                (n_frames, 3),
                            ),
                            dtype=np.float32,
                        )
                    mic_pos_f32 = np.ascontiguousarray(mic_pos, dtype=np.float32)
                    vis_res = cpp_geometry.check_path_visibility(
                        src_pos_f32,
                        mic_pos_f32,
                        np.asarray(seq_flat, dtype=np.int32),
                        np.asarray(seq_off, dtype=np.int32),
                        num_threads,
                    )
                    vis_raw = np.asarray(vis_res.visible, dtype=bool)
                    if mic_inside is not None:
                        vis_raw = vis_raw & mic_inside[None, :]
                    active_mask = np.any(vis_raw, axis=1)
                    if not np.any(active_mask):
                        geom_cache[(m_idx, s_idx)] = (
                            np.zeros((0, n_frames), dtype=np.float64),
                            np.zeros((0, n_frames), dtype=np.float64),
                            np.zeros((0, n_frames, 3), dtype=np.float64),
                            np.zeros((0, n_frames, 3), dtype=np.float64),
                            None,
                            np.zeros(0, dtype=np.int32),
                            None,
                            0,
                            0.0,
                        )
                        continue

                    vis_raw = vis_raw[active_mask]
                    dist = dist[active_mask]
                    t_emit = t_emit[active_mask]
                    band_att = band_att[active_mask]
                    mic_dirs = np.asarray(
                        vis_res.mic_arrive_dirs, dtype=np.float64
                    ).reshape(n_p, n_frames, 3)[active_mask]
                    src_dirs = np.asarray(
                        vis_res.src_depart_dirs, dtype=np.float64
                    ).reshape(n_p, n_frames, 3)[active_mask]
                    vis_smooth = _raised_cosine_smooth(vis_raw, fade_frames)

                # Mean visible distance per path over active frames [0, duration]
                # (excluding endpoint-clamped ring-out tail) for air absorption filter.
                vis_w = np.maximum(vis_smooth[:, active_frame_mask], 0.0)
                dist_act = dist[:, active_frame_mask]
                w_sum = np.sum(vis_w, axis=1)
                dist_ref = np.where(
                    w_sum > 1e-12,
                    np.sum(dist_act * vis_w, axis=1)
                    / np.where(w_sum > 1e-12, w_sum, 1.0),
                    np.mean(dist_act, axis=1),
                )
                scalar_att, filt_idx, path_filters, trim_offset = _build_path_filters(
                    band_att,
                    dist_ref,
                    n_bands if not is_anechoic else 1,
                    air_abs_coeffs,
                    octave_bands,
                    min_phase,
                )

                delays_samples = np.ascontiguousarray(
                    (dist / c) * float(fs), dtype=np.float64
                )
                # On occluded fade-in/fade-out frames (~vis_raw), floor the distance
                # used for 1/d geometric spreading by each path's minimum physically
                # visible distance so invalid mirror images crossing near the mic
                # cannot cause unphysical 1/d gain explosions.
                if vis_raw is not None:
                    d_min_vis = np.min(np.where(vis_raw, dist, np.inf), axis=1)
                    d_min_vis = np.where(np.isfinite(d_min_vis), d_min_vis, 1e-6)
                    d_gain = np.where(
                        vis_raw, dist, np.maximum(dist, d_min_vis[:, None])
                    )
                else:
                    d_gain = dist
                inv_dist = np.where(d_gain > 1e-6, 1.0 / np.maximum(d_gain, 1e-6), 0.0)
                base_gains = np.ascontiguousarray(
                    scalar_att[:, None] * inv_dist * vis_smooth, dtype=np.float64
                )

                # Source body rotation at retarded emission time t_emit (only when directional)
                if not src_needs_rot:
                    src_rot = None
                elif (
                    src.is_moving
                    and isinstance(src.position, Trajectory)
                    and src.position.has_orientation
                ):
                    t_hi = max(src.position.t_start, min(src.position.t_end, duration))
                    t_q = np.clip(t_emit, src.position.t_start, t_hi)
                    src_rot = src.position.rotation_at(t_q)  # (n_paths, n_frames, 3, 3)
                else:
                    src_rot = _eval_rot_clamped(src, t_active, max_time=duration)

                max_delay = (
                    float(np.max(delays_samples)) if delays_samples.size > 0 else 0.0
                )
                geom_cache[(m_idx, s_idx)] = (
                    delays_samples,
                    base_gains,
                    mic_dirs,
                    src_dirs,
                    src_rot,
                    filt_idx,
                    path_filters,
                    trim_offset,
                    max_delay,
                )

        # Assemble per-channel (rx, tx) DynamicISMPair objects applying channel directivities
        ism_pairs = [[None] * n_tx for _ in range(n_rx)]
        for rx in range(n_rx):
            m_idx = rx_parent[rx]
            mic_dir = rx_dirs[rx]
            mic_rot = mic_rot_by_obj[m_idx]
            for tx in range(n_tx):
                s_idx = tx_parent[tx]
                src_dir = tx_dirs[tx]
                (
                    delays_samples,
                    base_gains,
                    mic_dirs,
                    src_dirs,
                    src_rot,
                    filt_idx,
                    path_filters,
                    trim_offset,
                    max_delay,
                ) = geom_cache[(m_idx, s_idx)]

                if delays_samples.shape[0] == 0:
                    ism_pairs[rx][tx] = _DynamicISMPair(
                        delays_samples=delays_samples,
                        gains=base_gains,
                        filter_indices=filt_idx,
                        path_filters=path_filters,
                        filter_trim_offset=trim_offset,
                        max_delay_samples=0.0,
                    )
                    continue

                gains = base_gains.copy()
                pair_delays = delays_samples
                mic_ir_track: Optional[_DynamicIRTrack] = None
                src_ir_track: Optional[_DynamicIRTrack] = None

                if mic_dir is not None:
                    if _is_multi_tap_ir(mic_dir):
                        assert isinstance(mic_dir, MeasuredDirectivity)
                        mic_ir_track, mic_onset = _eval_measured_ir_track(
                            mic_dir, mic_dirs, mic_rot
                        )
                        pair_delays = np.ascontiguousarray(
                            pair_delays + mic_onset, dtype=np.float64
                        )
                    else:
                        gains *= _eval_directivity_gains(mic_dir, mic_dirs, mic_rot)

                if src_dir is not None:
                    assert src_rot is not None
                    if _is_multi_tap_ir(src_dir):
                        assert isinstance(src_dir, MeasuredDirectivity)
                        src_ir_track, src_onset = _eval_measured_ir_track(
                            src_dir, src_dirs, src_rot
                        )
                        pair_delays = np.ascontiguousarray(
                            pair_delays + src_onset, dtype=np.float64
                        )
                    else:
                        gains *= _eval_directivity_gains(src_dir, src_dirs, src_rot)

                pair_max_delay = (
                    float(np.max(pair_delays)) if pair_delays.size > 0 else max_delay
                )
                ism_pairs[rx][tx] = _DynamicISMPair(
                    delays_samples=pair_delays,
                    gains=np.ascontiguousarray(gains, dtype=np.float64),
                    filter_indices=filt_idx,
                    path_filters=path_filters,
                    filter_trim_offset=trim_offset,
                    max_delay_samples=pair_max_delay,
                    mic_ir_track=mic_ir_track,
                    src_ir_track=src_ir_track,
                )

    rt_data: Optional[_DynamicRTData] = None
    if rt_anchor_synth_fn is not None:
        anchor_times = select_rt_anchor_times(
            sources,
            mics,
            t_check,
            duration,
            dynamic_config.rt_max_dist,
            dynamic_config.rt_max_angle,
        )
        anchor_rirs = rt_anchor_synth_fn(anchor_times)
        rt_data = _DynamicRTData(anchor_times=anchor_times, anchor_rirs=anchor_rirs)

    has_moving_mics = any(m.is_moving for m in mics)
    static_mic_positions = None
    if not has_moving_mics:
        static_mic_positions = np.stack(
            [
                np.asarray(mics[rx_parent[rx]].position, dtype=np.float64)
                for rx in range(n_rx)
            ],
            axis=0,
        )
    has_dir_mics = any(_is_directional_directivity(d) for d in rx_dirs)

    return DynamicResult(
        fs=fs,
        duration=duration,
        control_times=t_ctrl,
        hop_samples=hop_samples,
        dynamic_config=dynamic_config,
        ism_pairs=ism_pairs,
        mic_channel_counts=tuple(mic_channel_counts),
        source_channel_counts=tuple(source_channel_counts),
        speed_of_sound=c,
        hpf_sos=hpf_sos,
        static_mic_positions=static_mic_positions,
        has_directional_mics=has_dir_mics,
        has_moving_mics=has_moving_mics,
        num_threads=num_threads,
        rt_data=rt_data,
    )
