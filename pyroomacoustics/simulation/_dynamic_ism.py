# Retarded-time ISM path tracking, visibility gating, and wall/air path filter building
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
"""Internal helpers for dynamic ISM path discovery, retarded-time solving, and pair assembly."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .. import libroom
from ..directivities import Directivity, MeasuredDirectivity
from ._dynamic_directivity import (
    _DynamicIRTrack,
    _eval_directivity_gains,
    _eval_measured_ir_track,
    _is_multi_tap_ir,
)
from ._dynamic_rt import _eval_pos_clamped, _eval_rot_clamped
from .config import DynamicConfig
from .geometry import AnechoicGeometry, RoomGeometry, ShoeBoxGeometry
from .trajectory import Trajectory
from .transducers import Microphone, Source


@dataclass(frozen=True)
class _DynamicISMPair:
    """Precomputed time-varying ISM paths for one ``(rx_ch, tx_ch)`` pair."""

    # Fractional delays in samples (propagation + measured onset delays), shape (n_paths, n_frames)
    delays_samples: np.ndarray
    # Scalar amplitude (1/d * vis * dir_gains * scalar_wall_att), shape (n_paths, n_frames)
    gains: np.ndarray
    # Index mapping each path to a unique LTI filter row in `path_filters` (int32, shape (n_paths,))
    filter_indices: np.ndarray
    # Optional unique per-path FIR filters of shape (n_unique_filters, filter_len), or None
    path_filters: Optional[np.ndarray]
    # Linear-phase trim offset (0 for min_phase or single-band; n_fft // 2 for linear-phase multiband)
    filter_trim_offset: int
    # Maximum delay in samples across all active frames (for output tail length calculation)
    max_delay_samples: float
    # Optional time-varying minimum-phase receiver IR directivity track (e.g. SOFA HRTF)
    mic_ir_track: Optional[_DynamicIRTrack] = None
    # Optional time-varying minimum-phase source IR directivity track
    src_ir_track: Optional[_DynamicIRTrack] = None

    @classmethod
    def empty(cls, n_frames: int) -> "_DynamicISMPair":
        return cls(
            delays_samples=np.zeros((0, n_frames), dtype=np.float64),
            gains=np.zeros((0, n_frames), dtype=np.float64),
            filter_indices=np.zeros(0, dtype=np.int32),
            path_filters=None,
            filter_trim_offset=0,
            max_delay_samples=0.0,
        )


@dataclass(frozen=True)
class _PairGeometry:
    """Shared geometric ISM path tracks for one logical ``(mic_obj, src_obj)`` pair."""

    delays_samples: np.ndarray
    base_gains: np.ndarray
    mic_dirs: np.ndarray
    src_dirs: np.ndarray
    src_rot: Optional[np.ndarray]
    filter_indices: np.ndarray
    path_filters: Optional[np.ndarray]
    trim_offset: int
    max_delay: float

    @classmethod
    def empty(cls, n_frames: int) -> "_PairGeometry":
        return cls(
            delays_samples=np.zeros((0, n_frames), dtype=np.float64),
            base_gains=np.zeros((0, n_frames), dtype=np.float64),
            mic_dirs=np.zeros((0, n_frames, 3), dtype=np.float64),
            src_dirs=np.zeros((0, n_frames, 3), dtype=np.float64),
            src_rot=None,
            filter_indices=np.zeros(0, dtype=np.int32),
            path_filters=None,
            trim_offset=0,
            max_delay=0.0,
        )


@dataclass(frozen=True)
class _ControlGrid:
    """Control-rate timeline aligned so ``duration`` lands on an exact hop."""

    t_ctrl: np.ndarray
    t_active: np.ndarray
    t_check: np.ndarray
    active_frame_mask: np.ndarray
    hop_samples: float
    n_frames: int
    n_unique_active: int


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
        if np.all(row == row[0]):
            out[p] = row
        else:
            padded = np.pad(row, (half, half), mode="edge")
            out[p] = np.convolve(padded, kernel, mode="valid")
    return out


def _shoebox_lattice_paths(
    room_size: np.ndarray,
    wall_transmission: np.ndarray,
    wall_scatter: np.ndarray,
    max_order: int,
    is_hybrid: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build all 3D ShoeBox reflection lattice transforms up to ``max_order``.

    Returns ``(H, b, att, signs)`` with ``img = H @ src + b`` and axis parity
    signs matching ``Geometry::image_source_shoebox``.
    """
    n_bands = wall_transmission.shape[0]
    eff_trans = wall_transmission.astype(np.float64).copy()
    if is_hybrid:
        eff_trans *= np.sqrt(np.maximum(0.0, 1.0 - wall_scatter.astype(np.float64)))

    # Wall order in ShoeBoxGeometry: 0=west(x=0), 1=east(x=Lx), 2=south(y=0),
    # 3=north(y=Ly), 4=floor(z=0), 5=ceiling(z=Lz).
    H_list, b_list, att_list, sign_list = [], [], [], []
    for pz in range(-max_order, max_order + 1):
        y_max = max_order - abs(pz)
        for py in range(-y_max, y_max + 1):
            x_max = y_max - abs(py)
            for px in range(-x_max, x_max + 1):
                h_diag = np.empty(3, dtype=np.float64)
                b_vec = np.empty(3, dtype=np.float64)
                s_vec = np.empty(3, dtype=np.float64)
                att_vec = np.ones(n_bands, dtype=np.float64)

                for d, p in enumerate((px, py, pz)):
                    L = float(room_size[d])
                    odd = (abs(p) & 1) != 0
                    h_diag[d] = -1.0 if odd else 1.0
                    b_vec[d] = p * L + (L if odd else 0.0)
                    s_vec[d] = 1.0 if odd else -1.0

                    if p > 0:
                        p1, p2 = p // 2, (p + 1) // 2
                    elif p < 0:
                        ap = -p
                        p1, p2 = (ap + 1) // 2, ap // 2
                    else:
                        p1 = p2 = 0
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
    """
    n_paths = H.shape[0]
    n_frames = t_ctrl.shape[0]

    if not src.is_moving:
        s0 = np.asarray(src.position, dtype=np.float64)
        img0 = np.einsum("pij,j->pi", H, s0) + b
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

    for _ in range(max(0, int(retarded_iters))):
        t_q = np.clip(t_e, t_min, t_max)
        s_pos = traj.position_at(t_q)
        img_pos = np.einsum("pij,pfj->pfi", H, s_pos) + b[:, None, :]
        diff = img_pos - mic_pos_ctrl[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)

        f_val = t_e - t_ctrl[None, :] + dist / c
        in_span = (t_e >= t_min) & (t_e <= t_max)
        if np.any(in_span):
            v_s = np.where(in_span[..., None], traj.velocity_at(t_q), 0.0)
            v_img = np.einsum("pij,pfj->pfi", H, v_s)
            dot = np.sum(diff * v_img, axis=-1)
            safe_d = np.where(dist > 1e-12, dist, 1.0)
            df = np.maximum(1.0 + np.where(dist > 1e-12, dot / (c * safe_d), 0.0), 1e-3)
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
    """
    n_paths = band_att.shape[0]
    if n_paths == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32), None, 0

    if n_bands == 1 and air_abs_coeffs is None:
        return (
            np.ascontiguousarray(band_att[:, 0], dtype=np.float64),
            np.zeros(n_paths, dtype=np.int32),
            None,
            0,
        )

    if n_bands == 1 and air_abs_coeffs is not None:
        eff_att = np.broadcast_to(band_att, (n_paths, air_abs_coeffs.shape[0])).copy()
    else:
        eff_att = band_att.astype(np.float64).copy()

    if air_abs_coeffs is not None:
        eff_att *= np.exp(-0.5 * dist_ref[:, None] * air_abs_coeffs[None, :])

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

    unique_arr = np.stack(unique_atts, axis=0)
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
    seen: Dict[Tuple[int, ...], None] = {(): None}
    if max_order == 0:
        return [()]

    t_active = np.minimum(t_ctrl, duration)
    if not src.is_moving:
        mic_all = _eval_pos_clamped(mic, t_active, max_time=duration)
        if mic_all.shape[0] > 500:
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
            seen[tuple(int(w) for w in seq_data[seq_off[idx] : seq_off[idx + 1]])] = (
                None
            )
        return list(seen.keys())

    # Moving source: sample discovery timestamps by 0.10 m spatial step (and
    # <= 0.10 s time gap) so narrow STL facets and doorways are not skipped.
    src_all = _eval_pos_clamped(src, t_active, max_time=duration)
    mic_all = _eval_pos_clamped(mic, t_active, max_time=duration)
    disc_times = {float(t_active[0]), float(t_active[-1])}
    last_s, last_m, last_t = src_all[0], mic_all[0], float(t_active[0])
    for i in range(1, t_active.shape[0] - 1):
        ti = float(t_active[i])
        if (
            float(np.linalg.norm(src_all[i] - last_s)) >= 0.10
            or float(np.linalg.norm(mic_all[i] - last_m)) >= 0.10
            or (ti - last_t) >= 0.10
        ):
            disc_times.add(ti)
            last_s, last_m, last_t = src_all[i], mic_all[i], ti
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
    mic_static = (
        None
        if mic.is_moving
        else np.ascontiguousarray(
            np.asarray(mic.position, dtype=np.float32)[None, :], dtype=np.float32
        )
    )

    for d_idx in range(t_disc.shape[0]):
        if mic_static is not None:
            mic_batch = mic_static
        else:
            t_d = float(t_disc[d_idx])
            t_hi = min(duration, t_d + est_max_delay)
            t_mic_q = (
                np.linspace(t_d, t_hi, 5)
                if t_hi > t_d + 1e-9
                else np.array([t_d], dtype=np.float64)
            )
            mic_batch = np.ascontiguousarray(
                _eval_pos_clamped(mic, t_mic_q, max_time=duration), dtype=np.float32
            )
        ism_res = cpp_geometry.image_source_model(
            src_disc[d_idx], mic_batch, max_order, is_hybrid, num_threads
        )
        seq_data = np.asarray(ism_res.wall_seq_data, dtype=np.int32)
        seq_off = np.asarray(ism_res.wall_seq_offsets, dtype=np.int32)
        for idx in range(int(ism_res.n_images)):
            seen[tuple(int(w) for w in seq_data[seq_off[idx] : seq_off[idx + 1]])] = (
                None
            )

    return list(seen.keys())


def _validate_dynamic_directivities(
    sources: Tuple[Source, ...], mics: Tuple[Microphone, ...], fs: Union[int, float]
) -> None:
    """Reject unsupported custom multi-tap IRs and mismatched MeasuredDirectivity fs."""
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


def _build_control_grid(
    geometry: RoomGeometry,
    cpp_geometry: Optional[libroom.Geometry],
    sources: Tuple[Source, ...],
    mics: Tuple[Microphone, ...],
    fs: Union[int, float],
    c: float,
    max_order: Optional[int],
    duration: float,
    dynamic_config: DynamicConfig,
) -> _ControlGrid:
    """Construct the control-rate timeline including any moving-source ring-out tail."""
    extra_tail_sec = 0.0
    if max_order is not None and any(s.is_moving for s in sources):
        if isinstance(geometry, AnechoicGeometry):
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
                    max_d = max(max_d, d_ms)
            extra_tail_sec = max_d / c
        elif isinstance(geometry, ShoeBoxGeometry):
            assert cpp_geometry is not None
            diag = float(
                np.linalg.norm(np.asarray(cpp_geometry.shoebox_size, dtype=np.float64))
            )
            extra_tail_sec = (max_order + 1) * diag / c
        else:
            assert cpp_geometry is not None
            extra_tail_sec = (max_order + 1) * float(cpp_geometry.max_dist) / c

    n_active_hops = max(1, int(math.ceil(duration * dynamic_config.update_rate)))
    dt_hop = duration / float(n_active_hops)
    hop_samples = dt_hop * float(fs)
    n_tail_hops = int(math.ceil(extra_tail_sec / dt_hop)) if extra_tail_sec > 0.0 else 0
    n_frames = n_active_hops + n_tail_hops + 1
    t_ctrl = np.arange(n_frames, dtype=np.float64) * dt_hop
    t_ctrl[n_active_hops] = duration
    t_active = np.minimum(t_ctrl, duration)
    n_unique_active = n_active_hops + 1
    return _ControlGrid(
        t_ctrl=t_ctrl,
        t_active=t_active,
        t_check=t_active[:n_unique_active],
        active_frame_mask=np.arange(n_frames) <= n_active_hops,
        hop_samples=hop_samples,
        n_frames=n_frames,
        n_unique_active=n_unique_active,
    )


def _validate_moving_sources(
    sources: Tuple[Source, ...],
    t_check: np.ndarray,
    duration: float,
    c: float,
    is_anechoic: bool,
    cpp_geometry: Optional[libroom.Geometry],
) -> None:
    """Verify subsonic source speed and room containment on the active control grid."""
    for s_idx, src in enumerate(sources):
        if not src.is_moving:
            continue
        tr = src.position
        assert isinstance(tr, Trajectory)
        t_hi = max(tr.t_start, min(tr.t_end, duration))
        v_pts = tr.velocity_at(np.clip(t_check, tr.t_start, t_hi))
        max_speed = float(np.max(np.linalg.norm(v_pts, axis=-1))) if v_pts.size else 0.0
        if tr.interpolation == "linear" and tr.n_keyframes > 1:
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
                _eval_pos_clamped(src, t_check, max_time=duration), dtype=np.float32
            )
            for f_idx in range(s_pts.shape[0]):
                if not cpp_geometry.contains(s_pts[f_idx], True):
                    raise ValueError(
                        f"Source {s_idx} trajectory leaves the room at t="
                        f"{float(t_check[f_idx]):.4f} s "
                        f"(position {s_pts[f_idx].tolist()})."
                    )


def _finalize_pair_geometry(
    *,
    src: Source,
    dist: np.ndarray,
    t_emit: np.ndarray,
    band_att: np.ndarray,
    mic_dirs: np.ndarray,
    src_dirs: np.ndarray,
    vis_raw: Optional[np.ndarray],
    vis_smooth: np.ndarray,
    grid: _ControlGrid,
    fs: Union[int, float],
    c: float,
    n_bands: int,
    is_anechoic: bool,
    air_abs_coeffs: Optional[np.ndarray],
    octave_bands,
    min_phase: bool,
    duration: float,
) -> _PairGeometry:
    """Build path filters, 1/d gains (with occlusion floor), delays, and retarded src rotation."""
    vis_w = np.maximum(vis_smooth[:, grid.active_frame_mask], 0.0)
    dist_act = dist[:, grid.active_frame_mask]
    w_sum = np.sum(vis_w, axis=1)
    dist_ref = np.where(
        w_sum > 1e-12,
        np.sum(dist_act * vis_w, axis=1) / np.where(w_sum > 1e-12, w_sum, 1.0),
        np.mean(dist_act, axis=1),
    )
    scalar_att, filt_idx, path_filters, trim_offset = _build_path_filters(
        band_att,
        dist_ref,
        1 if is_anechoic else n_bands,
        air_abs_coeffs,
        octave_bands,
        min_phase,
    )

    delays_samples = np.ascontiguousarray((dist / c) * float(fs), dtype=np.float64)
    if vis_raw is not None:
        d_min_vis = np.min(np.where(vis_raw, dist, np.inf), axis=1)
        d_min_vis = np.where(np.isfinite(d_min_vis), d_min_vis, 1e-6)
        d_gain = np.where(vis_raw, dist, np.maximum(dist, d_min_vis[:, None]))
    else:
        d_gain = dist
    inv_dist = np.where(d_gain > 1e-6, 1.0 / np.maximum(d_gain, 1e-6), 0.0)
    base_gains = np.ascontiguousarray(
        scalar_att[:, None] * inv_dist * vis_smooth, dtype=np.float64
    )

    src_needs_rot = any(d is not None for d in src.directivities)
    if not src_needs_rot:
        src_rot = None
    elif (
        src.is_moving
        and isinstance(src.position, Trajectory)
        and src.position.has_orientation
    ):
        t_hi = max(src.position.t_start, min(src.position.t_end, duration))
        src_rot = src.position.rotation_at(np.clip(t_emit, src.position.t_start, t_hi))
    else:
        src_rot = _eval_rot_clamped(src, grid.t_active, max_time=duration)

    max_delay = float(np.max(delays_samples)) if delays_samples.size > 0 else 0.0
    return _PairGeometry(
        delays_samples=delays_samples,
        base_gains=base_gains,
        mic_dirs=mic_dirs,
        src_dirs=src_dirs,
        src_rot=src_rot,
        filter_indices=filt_idx,
        path_filters=path_filters,
        trim_offset=trim_offset,
        max_delay=max_delay,
    )


def _trace_pair_shoebox_or_anechoic(
    *,
    src: Source,
    mic_pos: np.ndarray,
    mic_inside: Optional[np.ndarray],
    sb_lattice: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    grid: _ControlGrid,
    c: float,
    retarded_iters: int,
    fade_frames: int,
    duration: float,
    finalize_kwargs: dict,
) -> _PairGeometry:
    """Compute shared geometric path tracks for one pair in Anechoic/ShoeBox geometry."""
    if mic_inside is not None and not np.any(mic_inside):
        return _PairGeometry.empty(grid.n_frames)
    H, b, band_att, signs = sb_lattice
    t_emit, _, img_pos, dist = _solve_retarded_positions(
        src, mic_pos, grid.t_ctrl, H, b, c, retarded_iters, max_time=duration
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
    return _finalize_pair_geometry(
        src=src,
        dist=dist,
        t_emit=t_emit,
        band_att=band_att,
        mic_dirs=mic_dirs,
        src_dirs=src_dirs,
        vis_raw=vis_raw,
        vis_smooth=vis_smooth,
        grid=grid,
        c=c,
        duration=duration,
        **finalize_kwargs,
    )


def _trace_pair_general(
    *,
    cpp_geometry: libroom.Geometry,
    src: Source,
    mic: Microphone,
    mic_pos: np.ndarray,
    mic_inside: Optional[np.ndarray],
    wall_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray],
    grid: _ControlGrid,
    c: float,
    max_order: int,
    is_hybrid: bool,
    retarded_iters: int,
    fade_frames: int,
    num_threads: int,
    duration: float,
    finalize_kwargs: dict,
) -> _PairGeometry:
    """Compute shared geometric path tracks for one pair in a general 3D mesh/polygon room."""
    wall_origins, wall_normals, wall_eff_trans = wall_arrays
    seqs = _discover_general_wall_sequences(
        cpp_geometry,
        src,
        mic,
        grid.t_ctrl,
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
    t_emit, s_pos, _, dist = _solve_retarded_positions(
        src, mic_pos, grid.t_ctrl, H, b, c, retarded_iters, max_time=duration
    )
    n_p = H.shape[0]
    if src.is_moving:
        src_pos_f32 = np.ascontiguousarray(
            s_pos.reshape(n_p * grid.n_frames, 3), dtype=np.float32
        )
    else:
        src_pos_f32 = np.ascontiguousarray(
            np.broadcast_to(
                np.asarray(src.position, dtype=np.float32)[None, :], (grid.n_frames, 3)
            ),
            dtype=np.float32,
        )
    vis_res = cpp_geometry.check_path_visibility(
        src_pos_f32,
        np.ascontiguousarray(mic_pos, dtype=np.float32),
        np.asarray(seq_flat, dtype=np.int32),
        np.asarray(seq_off, dtype=np.int32),
        num_threads,
    )
    vis_raw = np.asarray(vis_res.visible, dtype=bool)
    if mic_inside is not None:
        vis_raw = vis_raw & mic_inside[None, :]
    active_mask = np.any(vis_raw, axis=1)
    if not np.any(active_mask):
        return _PairGeometry.empty(grid.n_frames)

    vis_raw = vis_raw[active_mask]
    mic_dirs = np.asarray(vis_res.mic_arrive_dirs, dtype=np.float64).reshape(
        n_p, grid.n_frames, 3
    )[active_mask]
    src_dirs = np.asarray(vis_res.src_depart_dirs, dtype=np.float64).reshape(
        n_p, grid.n_frames, 3
    )[active_mask]
    return _finalize_pair_geometry(
        src=src,
        dist=dist[active_mask],
        t_emit=t_emit[active_mask],
        band_att=band_att[active_mask],
        mic_dirs=mic_dirs,
        src_dirs=src_dirs,
        vis_raw=vis_raw,
        vis_smooth=_raised_cosine_smooth(vis_raw, fade_frames),
        grid=grid,
        c=c,
        duration=duration,
        **finalize_kwargs,
    )


def _assemble_ism_pair(
    geom: _PairGeometry,
    mic_dir: Optional[Directivity],
    mic_rot: np.ndarray,
    src_dir: Optional[Directivity],
) -> _DynamicISMPair:
    """Apply receiver/source directivities (scalar or MeasuredDirectivity) to shared pair geometry."""
    if geom.delays_samples.shape[0] == 0:
        return _DynamicISMPair(
            delays_samples=geom.delays_samples,
            gains=geom.base_gains,
            filter_indices=geom.filter_indices,
            path_filters=geom.path_filters,
            filter_trim_offset=geom.trim_offset,
            max_delay_samples=0.0,
        )

    gains = geom.base_gains.copy()
    pair_delays = geom.delays_samples
    mic_ir_track: Optional[_DynamicIRTrack] = None
    src_ir_track: Optional[_DynamicIRTrack] = None

    if mic_dir is not None:
        if _is_multi_tap_ir(mic_dir):
            assert isinstance(mic_dir, MeasuredDirectivity)
            mic_ir_track, mic_onset = _eval_measured_ir_track(
                mic_dir, geom.mic_dirs, mic_rot
            )
            pair_delays = np.ascontiguousarray(
                pair_delays + mic_onset, dtype=np.float64
            )
        else:
            gains *= _eval_directivity_gains(mic_dir, geom.mic_dirs, mic_rot)

    if src_dir is not None:
        assert geom.src_rot is not None
        if _is_multi_tap_ir(src_dir):
            assert isinstance(src_dir, MeasuredDirectivity)
            src_ir_track, src_onset = _eval_measured_ir_track(
                src_dir, geom.src_dirs, geom.src_rot
            )
            pair_delays = np.ascontiguousarray(
                pair_delays + src_onset, dtype=np.float64
            )
        else:
            gains *= _eval_directivity_gains(src_dir, geom.src_dirs, geom.src_rot)

    pair_max_delay = (
        float(np.max(pair_delays)) if pair_delays.size > 0 else geom.max_delay
    )
    return _DynamicISMPair(
        delays_samples=pair_delays,
        gains=np.ascontiguousarray(gains, dtype=np.float64),
        filter_indices=geom.filter_indices,
        path_filters=geom.path_filters,
        filter_trim_offset=geom.trim_offset,
        max_delay_samples=pair_max_delay,
        mic_ir_track=mic_ir_track,
        src_ir_track=src_ir_track,
    )
