# Coarse-anchor dynamic ray tracing scheduling and equal-power crossfade rendering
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
"""Internal helpers for trajectory clamping, RT anchor selection, and RT crossfading."""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.signal import fftconvolve

from .noise import _is_directional_directivity
from .trajectory import Trajectory
from .transducers import Microphone, Source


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


def _rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic rotation angle (degrees) between two 3x3 proper rotation matrices."""
    tr_val = float(np.trace(r_a.T @ r_b))
    return math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr_val - 1.0)))))


def _max_pose_delta(
    pos_tracks: List[np.ndarray],
    rot_tracks: List[Optional[np.ndarray]],
    frame_idx: int,
    ref_pos: List[np.ndarray],
    ref_rot: List[Optional[np.ndarray]],
) -> Tuple[float, float]:
    """Return ``(max_disp_m, max_angle_deg)`` across all transducers at ``frame_idx``."""
    max_disp = 0.0
    max_angle = 0.0
    for o_idx in range(len(pos_tracks)):
        disp = float(np.linalg.norm(pos_tracks[o_idx][frame_idx] - ref_pos[o_idx]))
        if disp > max_disp:
            max_disp = disp
        r_track = rot_tracks[o_idx]
        if r_track is not None:
            r_ref = ref_rot[o_idx]
            assert r_ref is not None
            angle_deg = _rotation_angle_deg(r_ref, r_track[frame_idx])
            if angle_deg > max_angle:
                max_angle = angle_deg
    return max_disp, max_angle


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

    Inserts a pre-motion anchor at the end of any stationary hold so RT
    crossfading remains strictly causal and never drifts before motion starts.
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
        max_disp, max_angle = _max_pose_delta(
            pos_tracks, rot_tracks, j, ref_pos, ref_rot
        )
        if max_disp <= 1e-9 and max_angle <= 1e-6:
            last_still_idx = j
        elif max_disp >= rt_max_dist or max_angle >= rt_max_angle:
            if last_still_idx > anchor_indices[-1]:
                anchor_indices.append(last_still_idx)
            anchor_indices.append(j)
            ref_pos = [p[j] for p in pos_tracks]
            ref_rot = [r[j] if r is not None else None for r in rot_tracks]
            last_still_idx = j

    # Always include final timestamp if any transducer moved/rotated since last anchor.
    last_idx = n_act - 1
    if anchor_indices[-1] != last_idx:
        max_disp, max_angle = _max_pose_delta(
            pos_tracks, rot_tracks, last_idx, ref_pos, ref_rot
        )
        if max_disp > 1e-9 or max_angle > 1e-6:
            if last_still_idx > anchor_indices[-1]:
                anchor_indices.append(last_still_idx)
            anchor_indices.append(last_idx)

    times = np.array([float(t_active[i]) for i in anchor_indices], dtype=np.float64)
    times.setflags(write=False)
    return times


@dataclass(frozen=True)
class _DynamicRTData:
    """Coarse spatial/angular RT anchor RIRs for equal-power crossfaded late tail."""

    # Strictly increasing anchor timestamps in seconds, shape (n_anchors,), float64
    anchor_times: np.ndarray
    # Per-anchor RT RIR arrays, each shape (n_rx, n_tx, L_a), float64 (zero-latency, fdl=0)
    anchor_rirs: Tuple[np.ndarray, ...]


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
        if u > 0:
            s_prev_end = runs[u - 1][2]
            b_in_full = s_hold_lo - s_prev_end
            hi_in = min(s_hold_lo, avail_hi)
            if b_in_full > 0 and hi_in > s_prev_end:
                alpha = np.arange(hi_in - s_prev_end, dtype=np.float64) / float(
                    b_in_full
                )
                out_buf[s_prev_end:hi_in] += (
                    np.sin(0.5 * math.pi * alpha) * conv[s_prev_end:hi_in]
                )

        # 2. Constant 1.0 hold over any stationary interval [s_hold_lo, s_hold_hi)
        if s_hold_hi > s_hold_lo and avail_hi > s_hold_lo:
            hi_hold = min(s_hold_hi, avail_hi)
            if hi_hold > s_hold_lo:
                out_buf[s_hold_lo:hi_hold] += conv[s_hold_lo:hi_hold]

        # 3. Right equal-power fade-out over [s_hold_hi, min(next_hold_lo, avail_hi)),
        #    or constant 1.0 hold through ring-out for the final run.
        if avail_hi > s_hold_hi:
            if u + 1 < n_runs:
                s_next_start = runs[u + 1][1]
                b_out_full = s_next_start - s_hold_hi
                hi_out = min(s_next_start, avail_hi)
                if b_out_full > 0 and hi_out > s_hold_hi:
                    alpha = np.arange(hi_out - s_hold_hi, dtype=np.float64) / float(
                        b_out_full
                    )
                    out_buf[s_hold_hi:hi_out] += (
                        np.cos(0.5 * math.pi * alpha) * conv[s_hold_hi:hi_out]
                    )
            else:
                out_buf[s_hold_hi:avail_hi] += conv[s_hold_hi:avail_hi]
