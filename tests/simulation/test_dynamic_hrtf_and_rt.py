# Tests for PR 3B: Dynamic MeasuredDirectivity (min-phase + ITD HRTFs) & coarse-anchor RT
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
import pickle

import numpy as np
import pytest
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation

import pyroomacoustics as pra
from pyroomacoustics.directivities import (
    Cardioid,
    DirectionVector,
    MeasuredDirectivity,
    Rotation3D,
)
from pyroomacoustics.doa import GridSphere, fibonacci_spherical_sampling
from pyroomacoustics.simulation import (
    AnechoicGeometry,
    ColoredNoise,
    DynamicConfig,
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    RenderResult,
    RIRConfig,
    RoomGeometry,
    ShoeBoxGeometry,
    Simulator,
    Source,
    Trajectory,
    WhiteNoise,
    compute_dynamic,
)


def _make_synthetic_binaural_hrtf(
    fs: int = 48000,
    n_points: int = 160,
    ir_len: int = 128,
    head_radius: float = 0.0875,
    c: float = 343.0,
    head_shadow: bool = True,
    base_delay_samp: float = 28.0,
):
    """
    Construct a realistic synthetic spherical binaural HRTF pair (left ear at +y,
    right ear at -y, facing +x) with smooth Woodworth-like ITD and optional
    frequency-dependent contralateral head shadowing.
    """
    pts = fibonacci_spherical_sampling(n_points=n_points)  # (3, N)
    grid = GridSphere(cartesian_points=pts)
    n = np.arange(ir_len, dtype=np.float64)
    n_fft = 256
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    irs_left = np.zeros((n_points, ir_len), dtype=np.float64)
    irs_right = np.zeros((n_points, ir_len), dtype=np.float64)

    max_half_itd_samp = (head_radius / c) * fs  # ~12.2 samp at 48 kHz -> ~24.5 samp ITD

    for ear_sign, irs in ((+1.0, irs_left), (-1.0, irs_right)):
        for i in range(n_points):
            u = pts[:, i]
            # Ipsilateral ear (ear_sign * u[1] > 0) arrives earlier; contralateral later.
            cos_ear = float(np.clip(ear_sign * u[1], -1.0, 1.0))
            tau = base_delay_samp - max_half_itd_samp * cos_ear

            if head_shadow:
                # Causal minimum-phase 1-pole head shadow: flat on ipsilateral side,
                # smooth HF roll-off on contralateral side, delayed by exact `tau`.
                contra = 0.5 * (1.0 - cos_ear)  # 0 ipsi .. 1 contra
                pole = 0.35 * contra
                h_lp = (1.0 - pole) * (pole**n)
                H = np.fft.rfft(h_lp, n=n_fft) * np.exp(
                    -2j * np.pi * freqs * (tau / fs)
                )
                irs[i] = np.fft.irfft(H, n=n_fft)[:ir_len]
            else:
                # Flat-magnitude fractional delay filter (shifted Kaiser window centered at tau).
                x = n - tau
                half = min(16.0, 0.25 * ir_len)
                w = np.where(
                    np.abs(x) < half,
                    np.i0(7.5 * np.sqrt(np.maximum(0.0, 1.0 - (x / half) ** 2)))
                    / np.i0(7.5),
                    0.0,
                )
                h = np.sinc(x) * w
                irs[i] = h / np.sum(h)

    # Share local KD-tree and triangulation cache between left & right ears.
    tri_cache = {}
    rot0 = Rotation3D([0.0], "z", degrees=True)
    d_left = MeasuredDirectivity(
        rot0, grid, irs_left, fs, _triangulation_cache=tri_cache
    )
    d_right = MeasuredDirectivity(
        rot0,
        grid,
        irs_right,
        fs,
        _local_kdtree=d_left._local_kdtree,
        _triangulation_cache=tri_cache,
    )
    return d_left, d_right, max_half_itd_samp


# ---------------------------------------------------------------------------
# 1. MeasuredDirectivity spherical min-phase + fractional-ITD decomposition
# ---------------------------------------------------------------------------


def test_measured_directivity_min_phase_triangulation_and_fallbacks():
    """Verify onset-delay accuracy, polarity preservation, partial/coplanar fallbacks, and caches."""
    fs = 48000
    d_left, d_right, max_half = _make_synthetic_binaural_hrtf(
        fs=fs, n_points=120, head_shadow=False, base_delay_samp=24.0
    )

    # Query on the grid and check onset delay accuracy (< 0.05 samples)
    dirs = d_left._local_dirs
    h_min, verts, weights, delays = d_left.get_min_phase_interpolation(dirs)
    expected = 24.0 - max_half * dirs[:, 1]
    assert h_min.shape == d_left._irs.shape
    assert np.max(np.abs(delays - expected)) < 0.05
    np.testing.assert_allclose(np.sum(weights, axis=-1), 1.0, atol=1e-12)
    assert np.all(weights >= 0.0)

    # Left and right ears share the same triangulation cache!
    d_right.get_min_phase_interpolation(np.array([[0.0, 1.0, 0.0]]))
    assert d_left._triangulation is d_right._triangulation

    # Polarity-inverted IR preserves sign and exact delay
    neg_ir = -d_left._irs
    d_neg = MeasuredDirectivity(
        Rotation3D([0.0], "z"), d_left._original_grid, neg_ir, fs
    )
    h_min_neg, _, _, delays_neg = d_neg.get_min_phase_interpolation(dirs[:5])
    assert np.max(np.abs(delays_neg - expected[:5])) < 0.05
    np.testing.assert_allclose(h_min_neg[:5], -h_min[:5], atol=1e-6)

    # Partial sphere (elevation >= -40 deg, like MIT KEMAR) and coplanar horizontal ring
    mask_partial = dirs[:, 2] >= np.sin(np.radians(-40.0))
    grid_partial = GridSphere(cartesian_points=dirs[mask_partial].T)
    d_partial = MeasuredDirectivity(
        Rotation3D([0.0], "z"), grid_partial, d_left._irs[mask_partial], fs
    )
    _, _, w_south, tau_south = d_partial.get_min_phase_interpolation(
        np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    )
    np.testing.assert_allclose(np.sum(w_south, axis=-1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(tau_south))

    # Coplanar 2D horizontal ring (ConvexHull fails -> graceful k-NN IDW fallback)
    az_ring = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    pts_ring = np.vstack([np.cos(az_ring), np.sin(az_ring), np.zeros_like(az_ring)])
    grid_ring = GridSphere(cartesian_points=pts_ring)
    d_ring = MeasuredDirectivity(
        Rotation3D([0.0], "z"), grid_ring, d_left._irs[:16], fs
    )
    _, _, w_ring, tau_ring = d_ring.get_min_phase_interpolation(
        np.array([[0.7, 0.7, 0.1], [1.0, 0.0, 0.0]])
    )
    np.testing.assert_allclose(np.sum(w_ring, axis=-1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(tau_ring))

    # Rotation3D.from_matrix validation & with_orientation cache sharing
    R = Rotation.from_euler("xyz", [15.0, -25.0, 60.0], degrees=True).as_matrix()
    r3d = Rotation3D.from_matrix(R)
    np.testing.assert_allclose(r3d._rot_matrix, R, atol=1e-12)
    d_rot = d_left.with_orientation(r3d)
    assert d_rot._local_kdtree is d_left._local_kdtree
    with pytest.raises(ValueError, match="proper orthogonal"):
        Rotation3D.from_matrix(2.0 * np.eye(3))

    # Mismatched sampling rate raises ValueError in compute_dynamic
    sim_bad_fs = Simulator(AnechoicGeometry(), fs=16000)
    with pytest.raises(ValueError, match="sampling rate"):
        sim_bad_fs.compute_dynamic(
            Source([2.0, 0.0, 0.0]),
            Microphone([0.0, 0.0, 0.0], directivity=d_left),
            duration=0.1,
        )


# ---------------------------------------------------------------------------
# 2. 10 kHz moving-tone comb-filter ripple (< 2 dB) & binaural ITD continuity
# ---------------------------------------------------------------------------


def test_10khz_moving_tone_comb_filter_ripple_below_2db():
    """
    A 10 kHz pure tone orbiting a binaural head with realistic Woodworth ITD
    (+-12.2 samples at 48 kHz) must stay free of crossfade comb-filter notches
    (envelope ripple < 2 dB), because ITD is routed through the C++ VDL while
    only phase-aligned minimum-phase filters are crossfaded.
    """
    fs = 48000
    d_left, d_right, _ = _make_synthetic_binaural_hrtf(
        fs=fs, n_points=180, head_shadow=False, base_delay_samp=28.0
    )

    # Rotate head 180 deg in 0.4 s at constant distance 3.0 m (no Doppler from
    # translation, only rapid HRTF ITD sweep across ~180 deg = 24.5 samples!).
    dur = 0.4
    r0 = Rotation.from_euler("z", -90.0, degrees=True)
    r1 = Rotation.from_euler("z", +90.0, degrees=True)
    tr_head = Trajectory(
        times=[0.0, dur],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        orientations=Rotation.concatenate([r0, r1]),
    )
    sim = Simulator(
        AnechoicGeometry(),
        fs=fs,
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=200.0),
        num_threads=2,
    )
    dyn = sim.compute_dynamic(
        Source([3.0, 0.0, 0.0]),
        Microphone(tr_head, directivity=[d_left, d_right]),
    )

    f0 = 10000.0
    t = np.arange(int(dur * fs)) / fs
    sig = np.sin(2.0 * np.pi * f0 * t)
    y = dyn.render(sig)
    assert y.shape[0] == 2

    # Compute short-window RMS envelope over the steady interior [0.05s, 0.35s]
    # (window = 48 samples = 1 ms = 10 cycles of 10 kHz, well below 5 ms hop so
    # any crossfade comb notch at hop boundaries is sharply resolved!).
    win = 48
    step = 24
    start = int(0.05 * fs)
    stop = int(0.35 * fs)
    for ch in range(2):
        env = np.array(
            [
                np.sqrt(np.mean(y[ch, i : i + win] ** 2))
                for i in range(start, stop - win, step)
            ]
        )
        ripple_db = 20.0 * np.log10(np.max(env) / np.maximum(np.min(env), 1e-12))
        assert (
            ripple_db < 2.0
        ), f"Channel {ch} 10 kHz comb-filter ripple too high: {ripple_db:.2f} dB"


def test_binaural_moving_head_itd_continuity_and_ild():
    """Rotating binaural head produces smooth, monotonic ITD & expected ILD signs."""
    fs = 48000
    d_left, d_right, max_half = _make_synthetic_binaural_hrtf(
        fs=fs, n_points=180, head_shadow=True, base_delay_samp=28.0
    )

    # Head at origin rotates from yaw = +90 deg (source at +x is on head's RIGHT,
    # body -y -> right ear leads!) through yaw = 0 deg (front, ITD = 0) to
    # yaw = -90 deg (source at +x is on head's LEFT, body +y -> left ear leads!).
    dur = 0.6
    r0 = Rotation.from_euler("z", +90.0, degrees=True)
    r1 = Rotation.from_euler("z", -90.0, degrees=True)
    tr_head = Trajectory(
        times=[0.0, dur],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        orientations=Rotation.concatenate([r0, r1]),
    )
    sim = Simulator(
        AnechoicGeometry(),
        fs=fs,
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=200.0),
    )
    dyn = sim.compute_dynamic(
        Source([3.0, 0.0, 0.0]),
        Microphone(tr_head, directivity=[d_left, d_right]),
    )

    rng = np.random.default_rng(123)
    sig = rng.standard_normal(int(dur * fs))
    y = dyn.render(sig)

    # Measure short-time cross-correlation ITD (tau_L - tau_R in samples) at 5 times:
    # At t = 0.05s (~+75 deg): right ear leads -> ITD = tau_L - tau_R > +15 samp
    # At t = 0.30s (0 deg, front): ITD ~= 0
    # At t = 0.55s (~-75 deg): left ear leads -> ITD = tau_L - tau_R < -15 samp
    max_lag = 40
    times_probe = [0.08, 0.19, 0.30, 0.41, 0.52]
    itds = []
    win = int(0.04 * fs)
    for tp in times_probe:
        c_idx = int((tp + 3.0 / 343.0) * fs)
        xl = y[0, c_idx - win // 2 : c_idx + win // 2]
        xr = y[1, c_idx - win // 2 : c_idx + win // 2]
        lags = np.arange(-max_lag, max_lag + 1)
        xc = np.array(
            [
                np.dot(
                    xl[max(0, lag) : win + min(0, lag)],
                    xr[max(0, -lag) : win + min(0, -lag)],
                )
                for lag in lags
            ]
        )
        itds.append(float(lags[int(np.argmax(xc))]))

    # Strictly monotonic decrease from right-leading (+ITD) through 0 to left-leading (-ITD)
    assert itds[0] > 12.0, f"Expected right-ear lead early, got ITD={itds[0]}"
    assert abs(itds[2]) <= 2.0, f"Expected ~0 ITD at front, got ITD={itds[2]}"
    assert itds[4] < -12.0, f"Expected left-ear lead late, got ITD={itds[4]}"
    assert all(
        itds[i] > itds[i + 1] for i in range(len(itds) - 1)
    ), f"Non-monotonic ITD: {itds}"

    # Verify ILD sign from head shadow (ipsilateral ear louder than contralateral)
    c_early = int((0.08 + 3.0 / 343.0) * fs)
    c_late = int((0.52 + 3.0 / 343.0) * fs)
    rms_l_early = np.sqrt(np.mean(y[0, c_early - 500 : c_early + 500] ** 2))
    rms_r_early = np.sqrt(np.mean(y[1, c_early - 500 : c_early + 500] ** 2))
    rms_l_late = np.sqrt(np.mean(y[0, c_late - 500 : c_late + 500] ** 2))
    rms_r_late = np.sqrt(np.mean(y[1, c_late - 500 : c_late + 500] ** 2))
    assert rms_r_early > 1.15 * rms_l_early
    assert rms_l_late > 1.15 * rms_r_late


# ---------------------------------------------------------------------------
# 3. Static-trajectory parity & double-sided MeasuredDirectivity (src + mic)
# ---------------------------------------------------------------------------


def test_measured_directivity_static_parity_and_double_sided():
    """Static Trajectory with MeasuredDirectivity (mic, src, and both) matches compute_rir."""
    fs = 16000
    d_left, d_right, _ = _make_synthetic_binaural_hrtf(
        fs=fs, n_points=1500, ir_len=64, head_shadow=True, base_delay_samp=16.0
    )
    t = np.arange(2000) / fs
    sig = (
        np.sin(2.0 * np.pi * 450.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1350.0 * t)
    ) * np.hanning(2000)

    # 1. Exact grid-vertex anechoic parity (< 1% error for both mic-only and src-only)
    u_exact = d_left._local_dirs[42]
    sim_an = Simulator(
        AnechoicGeometry(), fs=fs, rir=RIRConfig(hpf_enable=False, min_phase=False)
    )
    # Mic at origin, src at 3 * u_exact -> mic arrival direction is exact grid vertex u_exact
    y_st_mic = sim_an.compute_rir(
        Source(3.0 * u_exact),
        Microphone([0.0, 0.0, 0.0], directivity=[d_left, d_right]),
    ).render(sig)[:, sim_an.rir.frac_delay_length // 2 :]
    y_dy_mic = sim_an.compute_dynamic(
        Source(3.0 * u_exact),
        Microphone(
            Trajectory([0.0, 0.2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            directivity=[d_left, d_right],
        ),
    ).render(sig)
    n_an = min(y_st_mic.shape[1], y_dy_mic.shape[1])
    for ch in range(2):
        err_m = np.linalg.norm(
            y_dy_mic[ch, :n_an] - y_st_mic[ch, :n_an]
        ) / np.linalg.norm(y_st_mic[ch, :n_an])
        assert (
            err_m < 0.01
        ), f"Grid-vertex mic MeasuredDirectivity parity ch={ch}: {err_m:.4f}"

    # Src at origin, mic at 3 * u_exact -> src departure direction is exact grid vertex u_exact
    y_st_src = sim_an.compute_rir(
        Source([0.0, 0.0, 0.0], directivity=d_left),
        Microphone(3.0 * u_exact),
    ).render(sig)[0, sim_an.rir.frac_delay_length // 2 :]
    y_dy_src = sim_an.compute_dynamic(
        Source(
            Trajectory([0.0, 0.2], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            directivity=d_left,
        ),
        Microphone(3.0 * u_exact),
    ).render(sig)[0]
    n_s = min(len(y_st_src), len(y_dy_src))
    err_s = np.linalg.norm(y_dy_src[:n_s] - y_st_src[:n_s]) / np.linalg.norm(
        y_st_src[:n_s]
    )
    assert err_s < 0.01, f"Grid-vertex src MeasuredDirectivity parity: {err_s:.4f}"

    # 2. Multiband + air-absorption ShoeBox double-sided parity
    mat_mb = pra.Material(
        {
            "coeffs": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        }
    )
    geo = ShoeBoxGeometry([6.0, 5.0, 3.2], materials=mat_mb)
    sim = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=1),
        rt=None,
        rir=RIRConfig(hpf_enable=False, min_phase=False),
        num_threads=2,
    )

    src_p = [1.5, 1.8, 1.5]
    mic_p = [4.2, 3.3, 1.6]
    y_st = sim.compute_rir(
        Source(src_p, directivity=d_left),
        Microphone(mic_p, directivity=[d_left, d_right]),
    ).render(sig)
    fdl2 = sim.rir.frac_delay_length // 2
    y_st_al = y_st[:, fdl2:]

    dyn = sim.compute_dynamic(
        Source(Trajectory([0.0, 0.2], [src_p, src_p]), directivity=d_left),
        Microphone(
            Trajectory([0.0, 0.2], [mic_p, mic_p]), directivity=[d_left, d_right]
        ),
    )
    y_dy = dyn.render(sig)

    n_c = min(y_st_al.shape[1], y_dy.shape[1])
    for ch in range(2):
        # Smooth barycentric interp vs static nearest-neighbor lookup stays within ~6%
        rel_err = np.linalg.norm(y_dy[ch, :n_c] - y_st_al[ch, :n_c]) / np.linalg.norm(
            y_st_al[ch, :n_c]
        )
        assert (
            rel_err < 0.06
        ), f"Static MeasuredDirectivity parity ch={ch}: {rel_err:.4f}"

    # Moving double-sided MeasuredDirectivity: determinism across num_threads + pickle
    tr_s = Trajectory.linear(
        [1.5, 1.8, 1.5], [2.5, 2.2, 1.5], duration=0.2, orient_along_velocity=True
    )
    tr_m = Trajectory(
        times=[0.0, 0.2],
        positions=[[4.2, 3.3, 1.6], [4.0, 3.0, 1.6]],
        orientations=Rotation.from_euler("z", [[0.0], [60.0]], degrees=True),
    )
    dyn_mov = sim.compute_dynamic(
        Source(tr_s, directivity=d_left),
        Microphone(tr_m, directivity=[d_left, d_right]),
    )
    y_t1 = dyn_mov.render(sig, num_threads=1)
    y_t4 = dyn_mov.render(sig, num_threads=4)
    np.testing.assert_array_equal(y_t1, y_t4)

    dyn_p = pickle.loads(pickle.dumps(dyn_mov))
    np.testing.assert_array_equal(dyn_p.render(sig, num_threads=2), y_t1)


# ---------------------------------------------------------------------------
# 4. Coarse-anchor dynamic RT: anchor selection, equal-power continuity & hybrid
# ---------------------------------------------------------------------------


def test_dynamic_rt_anchor_selection_and_static_parity():
    """Verify RT anchor placement triggers on rt_max_dist / rt_max_angle and static RT parity."""
    fs = 16000
    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.2], materials=pra.Material(energy_absorption=0.25, scattering=0.3)
    )
    sim_rt_only = Simulator(
        geo,
        fs=fs,
        ism=None,
        rt=RayTracingConfig(n_rays=2000, receiver_radius=0.5, time_thres=0.5),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(rt_max_dist=0.5, rt_max_angle=25.0),
        num_threads=2,
    )

    # 1. Static scene -> single RT anchor at t=0.0, exact parity with compute_rir!
    src_p = [1.5, 1.5, 1.5]
    mic_p = [4.5, 3.5, 1.6]
    sig = np.random.default_rng(1).standard_normal(1600)
    y_st = sim_rt_only.compute_rir(Source(src_p), Microphone(mic_p), seed=77).render(
        sig
    )[0][sim_rt_only.rir.frac_delay_length // 2 :]

    dyn_static = sim_rt_only.compute_dynamic(
        Source(src_p), Microphone(mic_p), duration=0.2, seed=77
    )
    assert dyn_static.rt_anchor_times is not None
    assert dyn_static.rt_anchor_times.tolist() == [0.0]
    y_dy = dyn_static.render(sig)[0]
    # Both use same RT engine (different single-level RNG seed wrapper, so verify
    # matched diffuse energy envelope & length rather than bit-equality).
    n_c = min(len(y_st), len(y_dy))
    e_st = float(np.sum(y_st[:n_c] ** 2))
    e_dy = float(np.sum(y_dy[:n_c] ** 2))
    assert abs(e_dy - e_st) / max(e_st, 1e-12) < 0.15

    # 2. Translating source (2.0 m over 1.0 s, rt_max_dist=0.5 m) -> >= 5 anchors
    tr_walk = Trajectory.linear([1.0, 2.0, 1.5], [3.0, 2.0, 1.5], duration=1.0)
    dyn_walk = sim_rt_only.compute_dynamic(
        Source(tr_walk), Microphone([4.5, 3.5, 1.6]), seed=10
    )
    assert dyn_walk.rt_anchor_times is not None
    assert len(dyn_walk.rt_anchor_times) >= 5
    assert dyn_walk.rt_anchor_times[0] == 0.0
    assert dyn_walk.rt_anchor_times[-1] == pytest.approx(1.0)

    # 3. Stationary rotating directional mic (90 deg, rt_max_angle=25 deg) -> >= 4 anchors
    r0 = Rotation.from_euler("z", 0.0, degrees=True)
    r1 = Rotation.from_euler("z", 90.0, degrees=True)
    tr_rot = Trajectory(
        times=[0.0, 0.5],
        positions=[[4.0, 3.0, 1.5], [4.0, 3.0, 1.5]],
        orientations=Rotation.concatenate([r0, r1]),
    )
    card = Cardioid(DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True))
    dyn_rot_dir = sim_rt_only.compute_dynamic(
        Source([1.5, 1.5, 1.5]), Microphone(tr_rot, directivity=card), seed=11
    )
    assert len(dyn_rot_dir.rt_anchor_times) >= 4

    # Stationary rotating OMNIDIRECTIONAL mic should NOT spawn extra angle anchors!
    dyn_rot_omni = sim_rt_only.compute_dynamic(
        Source([1.5, 1.5, 1.5]), Microphone(tr_rot), seed=11
    )
    assert len(dyn_rot_omni.rt_anchor_times) == 1


def test_dynamic_rt_equal_power_energy_continuity_across_anchors():
    """
    Equal-power (cos/sin) RT crossfade preserves diffuse RMS energy across anchor
    midpoints with NO -3 dB linear-crossfade dip.
    """
    fs = 16000
    geo = ShoeBoxGeometry(
        [7.0, 6.0, 3.5], materials=pra.Material(energy_absorption=0.2, scattering=0.5)
    )
    # Place source moving slowly in center of room so diffuse RT energy is nearly
    # uniform across anchors; force frequent anchors (rt_max_dist=0.25 m).
    dur = 1.6
    tr = Trajectory.linear([2.5, 3.0, 1.7], [4.5, 3.0, 1.7], duration=dur)
    sim = Simulator(
        geo,
        fs=fs,
        ism=None,
        rt=RayTracingConfig(n_rays=3000, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(rt_max_dist=0.25),
        num_threads=2,
    )
    dyn = sim.compute_dynamic(Source(tr), Microphone([3.5, 1.5, 1.7]), seed=42)
    anchors = dyn.rt_anchor_times
    assert anchors is not None and len(anchors) >= 6

    # Stationary white-noise excitation so steady-state diffuse power should stay flat
    rng = np.random.default_rng(99)
    sig = rng.standard_normal(int(dur * fs))
    y = dyn.render(sig)[0]

    # Measure RMS at anchor timestamps vs at midpoints between anchors (skipping
    # initial 0.35 s build-up transient so diffuse tail is in steady state).
    win = int(0.05 * fs)
    anchor_rms = []
    mid_rms = []
    for a in range(1, len(anchors) - 1):
        ta = float(anchors[a])
        t_mid = 0.5 * (float(anchors[a]) + float(anchors[a + 1]))
        if ta < 0.35 or t_mid > dur - 0.1:
            continue
        ia = int(ta * fs)
        im = int(t_mid * fs)
        anchor_rms.append(
            float(np.sqrt(np.mean(y[ia - win // 2 : ia + win // 2] ** 2)))
        )
        mid_rms.append(float(np.sqrt(np.mean(y[im - win // 2 : im + win // 2] ** 2))))

    assert len(anchor_rms) >= 3
    ratio_db = 20.0 * np.log10(np.mean(mid_rms) / np.mean(anchor_rms))
    # Linear crossfade of uncorrelated diffuse tails drops -3.0 dB at midpoints;
    # equal-power cos/sin stays within ~+-1.2 dB!
    assert (
        abs(ratio_db) < 1.5
    ), f"RT crossfade energy dip/bump too large: {ratio_db:.2f} dB"


def test_full_hybrid_binaural_dynamic_scene_noise_determinism_and_pickle():
    """End-to-end PR 3B test: hybrid ISM + RT + moving binaural HRTF + Noise + pickle."""
    fs = 16000
    d_left, d_right, _ = _make_synthetic_binaural_hrtf(
        fs=fs, n_points=80, ir_len=64, head_shadow=True, base_delay_samp=14.0
    )
    corners = np.array(
        [[0.0, 0.0], [6.0, 0.0], [6.0, 3.5], [3.5, 3.5], [3.5, 6.0], [0.0, 6.0]]
    )
    geo = RoomGeometry.from_floorplan(
        corners,
        height=3.0,
        materials=pra.Material(energy_absorption=0.25, scattering=0.4),
    )

    dur = 0.5
    tr_src = Trajectory.linear([1.2, 1.2, 1.5], [2.4, 2.2, 1.5], duration=dur)
    tr_head = Trajectory(
        times=[0.0, dur],
        positions=[[4.5, 1.8, 1.6], [4.2, 1.8, 1.6]],
        orientations=Rotation.from_euler("z", [[180.0], [110.0]], degrees=True),
    )

    dyn1 = compute_dynamic(
        geo,
        Source(tr_src),
        Microphone(tr_head, directivity=[d_left, d_right]),
        fs=fs,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=1000, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(hpf_enable=True),
        dynamic=DynamicConfig(update_rate=100.0, rt_max_dist=0.5, rt_max_angle=30.0),
        num_threads=1,
        seed=2026,
    )
    dyn4 = compute_dynamic(
        geo,
        Source(tr_src),
        Microphone(tr_head, directivity=[d_left, d_right]),
        fs=fs,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=1000, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(hpf_enable=True),
        dynamic=DynamicConfig(update_rate=100.0, rt_max_dist=0.5, rt_max_angle=30.0),
        num_threads=4,
        seed=2026,
    )
    assert dyn1.n_mics == 2 and dyn1.mic_channel_counts == (2,)
    assert dyn1.rt_anchor_times is not None and len(dyn1.rt_anchor_times) >= 3

    sig = np.sin(2.0 * np.pi * 500.0 * np.arange(int(dur * fs)) / fs) * np.hanning(
        int(dur * fs)
    )
    res1 = dyn1.render(
        sig,
        noise=[WhiteNoise(snr=25.0), ColoredNoise(beta=1.0, snr=30.0)],
        seed=7,
        return_details=True,
    )
    res4 = dyn4.render(
        sig,
        noise=[WhiteNoise(snr=25.0), ColoredNoise(beta=1.0, snr=30.0)],
        seed=7,
        return_details=True,
    )
    assert isinstance(res1, RenderResult)
    assert res1.mix.shape[0] == 2 and res1.premix.shape == (1, 2, res1.mix.shape[1])
    assert np.all(np.isfinite(res1.mix))
    # Deterministic across num_threads=1 vs 4 (exact up to FP reduction order in C++ RT synth)
    np.testing.assert_allclose(res1.clean_mix, res4.clean_mix, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(res1.mix, res4.mix, atol=1e-10, rtol=1e-10)

    # Pickle round-trip reproduces identical binaural hybrid audio
    dyn_p = pickle.loads(pickle.dumps(dyn1))
    np.testing.assert_array_equal(dyn_p.render(sig), res1.clean_mix)


def test_pr3b_review_regressions():
    """Cover PR 3B review fixes: single-hemisphere cap triangulation, >3 kHz high-pass IR
    decomposition, unclamped short-signal crossfades, with_orientation cache sharing &
    sibling lock pickling, and rotating directional source + non-identity MeasuredDirectivity.
    """
    fs = 48000

    # 1. Single-hemisphere / spherical-cap MeasuredDirectivity (origin OUTSIDE ConvexHull!):
    #    on-axis query [1, 0, 0] MUST select local on-axis vertices, NEVER back-closing rim faces!
    pts_full = fibonacci_spherical_sampling(n_points=200)
    mask_cap = pts_full[0] >= 0.15  # strictly front cap (origin outside hull!)
    pts_cap = pts_full[:, mask_cap]
    n_cap = pts_cap.shape[1]
    ir_len = 64
    n = np.arange(ir_len, dtype=np.float64)
    # Assign distinct delay = 10 + 20 * (1 - x) so on-axis (x=1) has delay ~10, rim (x=0.15) has ~27!
    irs_cap = np.zeros((n_cap, ir_len))
    for i in range(n_cap):
        tau = 10.0 + 20.0 * (1.0 - pts_cap[0, i])
        x = n - tau
        w = np.where(
            np.abs(x) < 12.0,
            np.i0(7.5 * np.sqrt(np.maximum(0.0, 1.0 - (x / 12.0) ** 2))) / np.i0(7.5),
            0.0,
        )
        h = np.sinc(x) * w
        irs_cap[i] = h / np.sum(h)
    d_cap = MeasuredDirectivity(
        Rotation3D([0.0], "z"), GridSphere(cartesian_points=pts_cap), irs_cap, fs
    )
    _, v_axis, w_axis, tau_axis = d_cap.get_min_phase_interpolation(
        np.array([[1.0, 0.0, 0.0]])
    )
    # Selected vertices must all lie near +x (x > 0.85), NOT on the x=0.15 back-closing rim!
    assert np.all(
        pts_cap[0, v_axis[0]] > 0.85
    ), f"Back-closing rim selected: {pts_cap[0, v_axis[0]]}"
    assert abs(float(tau_axis[0]) - 10.0) < 1.0
    np.testing.assert_allclose(np.sum(w_axis), 1.0, atol=1e-12)

    # 1D input validation on get_min_phase_interpolation
    with pytest.raises(ValueError, match="shape"):
        d_cap.get_min_phase_interpolation(np.array([1.0, 0.0, 0.0]))

    # 2. High-pass / >5 kHz IR (causal minimum-phase Butterworth tweeter) recovers exact delay
    from scipy.signal import butter, sosfilt

    n_fft = 256
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    sos_hp = butter(4, 5000.0, btype="high", fs=fs, output="sos")
    imp_hp = np.zeros(ir_len, dtype=np.float64)
    imp_hp[0] = 1.0
    h_hp_base = sosfilt(sos_hp, imp_hp)
    H_hp_base = np.fft.rfft(h_hp_base, n=n_fft)
    irs_hp = np.zeros((n_cap, ir_len))
    true_tau_hp = np.zeros(n_cap)
    for i in range(n_cap):
        tau = 15.0 + 5.0 * pts_cap[1, i]
        true_tau_hp[i] = tau
        H_hp = H_hp_base * np.exp(-2j * np.pi * freqs * (tau / fs))
        irs_hp[i] = np.fft.irfft(H_hp, n=n_fft)[:ir_len]
    d_hp = MeasuredDirectivity(
        Rotation3D([0.0], "z"), GridSphere(cartesian_points=pts_cap), irs_hp, fs
    )
    _, _, _, tau_hp = d_hp.get_min_phase_interpolation(pts_cap.T)
    assert np.max(np.abs(tau_hp - true_tau_hp)) < 0.2

    # 3. Direct MeasuredDirectivity.with_orientation shares caches & preserves shared lock on pickle
    d_cloned = d_cap.with_orientation(Rotation3D([45.0], "z", degrees=True))
    assert d_cloned._triangulation_cache is d_cap._triangulation_cache
    assert d_cloned._min_phase_cache is d_cap._min_phase_cache
    assert d_cloned._areas_cache is d_cap._areas_cache
    d_pair_p = pickle.loads(pickle.dumps([d_cap, d_cloned]))
    assert d_pair_p[0]._cache_lock is d_pair_p[1]._cache_lock
    assert d_pair_p[0]._triangulation_cache is d_pair_p[1]._triangulation_cache

    # 4. Short signal rendered through a multi-anchor DynamicResult must NOT compress crossfades
    fs_rt = 16000
    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.2], materials=pra.Material(energy_absorption=0.3, scattering=0.4)
    )
    # Two very distinct anchor poses at t=0.0 and t=1.0 s (rt_max_dist=0.9 -> anchors at [0.0, 1.0])
    tr_long = Trajectory.linear([1.0, 1.0, 1.5], [4.5, 4.0, 1.5], duration=1.0)
    sim_rt = Simulator(
        geo,
        fs=fs_rt,
        ism=None,
        rt=RayTracingConfig(n_rays=600, receiver_radius=0.5, time_thres=0.25),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(rt_max_dist=2.0),
    )
    dyn_long = sim_rt.compute_dynamic(
        Source(tr_long), Microphone([3.0, 2.5, 1.5]), seed=5
    )
    assert len(dyn_long.rt_anchor_times) >= 2
    # Render a short 0.05 s pulse vs a full 0.5 s buffer containing the exact same 0.05 s pulse
    # followed by zeros -> the output over [0, n_short) MUST be bit-for-bit identical!
    pulse_short = np.random.default_rng(7).standard_normal(int(0.05 * fs_rt))
    pulse_padded = np.zeros(int(0.5 * fs_rt))
    pulse_padded[: len(pulse_short)] = pulse_short
    y_short = dyn_long.render(pulse_short)[0]
    y_padded = dyn_long.render(pulse_padded)[0]
    np.testing.assert_allclose(y_short, y_padded[: len(y_short)], atol=1e-12)

    # 5. Rotating directional source in RT + non-identity initial MeasuredDirectivity orientation
    d_l, d_r, _ = _make_synthetic_binaural_hrtf(
        fs=fs_rt, n_points=80, ir_len=64, head_shadow=True, base_delay_samp=14.0
    )
    d_l_rot30 = d_l.with_orientation(Rotation3D([30.0], "z", degrees=True))
    card_src = Cardioid(DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True))
    tr_s_rot = Trajectory(
        times=[0.0, 0.3],
        positions=[[1.5, 2.0, 1.5], [2.5, 2.0, 1.5]],
        orientations=Rotation.from_euler("z", [[0.0], [90.0]], degrees=True),
    )
    sim_hyb = Simulator(
        geo,
        fs=fs_rt,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=400, receiver_radius=0.5, time_thres=0.2),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(rt_max_dist=0.5, rt_max_angle=30.0),
    )
    dyn_hyb = sim_hyb.compute_dynamic(
        Source(tr_s_rot, directivity=[card_src, card_src]),
        Microphone([4.5, 2.5, 1.5], directivity=[d_l_rot30, d_r]),
        seed=13,
    )
    sig2 = np.random.default_rng(3).standard_normal((2, int(0.3 * fs_rt)))
    y_hyb = dyn_hyb.render(sig2)
    assert y_hyb.shape[0] == 2 and np.all(np.isfinite(y_hyb))

    # Complex matrix rejected by Rotation3D.from_matrix
    with pytest.raises(TypeError, match="complex"):
        Rotation3D.from_matrix(np.eye(3, dtype=np.complex128))


def test_pr3b_acoustics_audit_regressions():
    """Cover acoustics & DSP audit fixes:
    1. Super-hemisphere partial grid (el >= -40 deg, MIT-KEMAR-like) rejects
       bottom-hole chordal facets so floor reflections stay local (no ITD smear).
    2. Stationary-hold RT causality: no premature crossfade drift before motion
       begins, identical consecutive poses reuse one RT tensor, zero +3 dB bump,
       and pickle preserves hold-run deduplication.
    3. Zero-IR null vertex does not pull interpolated VDL onset delays toward 0.
    """
    fs = 48000

    # 1. Super-hemisphere partial grid (el >= -40 deg, origin strictly INSIDE hull!)
    pts_full = fibonacci_spherical_sampling(n_points=400)
    mask_kemar = pts_full[2] >= np.sin(np.deg2rad(-40.0))
    pts_kemar = pts_full[:, mask_kemar]
    n_k = pts_kemar.shape[1]
    ir_len = 64
    n = np.arange(ir_len, dtype=np.float64)
    irs_l = np.zeros((n_k, ir_len), dtype=np.float64)
    for i in range(n_k):
        # Left ear (+y): shorter delay on +y, longer on -y (ITD ~ +/-12 samples)
        tau = 20.0 - 12.0 * pts_kemar[1, i]
        x = n - tau
        w = np.where(
            np.abs(x) < 12.0,
            np.i0(7.5 * np.sqrt(np.maximum(0.0, 1.0 - (x / 12.0) ** 2))) / np.i0(7.5),
            0.0,
        )
        h = np.sinc(x) * w
        irs_l[i] = h / np.sum(h)
    d_kemar = MeasuredDirectivity(
        Rotation3D([0.0], "z"), GridSphere(cartesian_points=pts_kemar), irs_l, fs
    )
    # Query a floor reflection arriving from left-below (el = -65 deg, az = +90 deg)
    el_floor = np.deg2rad(-65.0)
    u_floor_left = np.array([[0.0, np.cos(el_floor), np.sin(el_floor)]])
    _, v_fl, w_fl, tau_fl = d_kemar.get_min_phase_interpolation(u_floor_left)
    # All selected vertices must lie on the LEFT (+y) rim, NEVER across the head!
    assert np.all(
        pts_kemar[1, v_fl[0]] > 0.5
    ), f"Bottom-hole chordal facet leaked opposite-side vertex: y={pts_kemar[1, v_fl[0]]}"
    # Left-ear delay on the left rim (~11 samples), NOT smeared to ~20 samples!
    assert float(tau_fl[0]) < 14.0, f"Floor reflection ITD smeared: tau={tau_fl[0]:.2f}"
    np.testing.assert_allclose(np.sum(w_fl), 1.0, atol=1e-12)

    # 2. Zero-IR null vertex must NOT pull onset delay toward 0
    irs_null = irs_l.copy()
    # Set every vertex near +x to constant tau = 20.0, and zero out the nearest vertex to +x
    for i in range(n_k):
        tau = 20.0
        x = n - tau
        w = np.where(
            np.abs(x) < 12.0,
            np.i0(7.5 * np.sqrt(np.maximum(0.0, 1.0 - (x / 12.0) ** 2))) / np.i0(7.5),
            0.0,
        )
        h = np.sinc(x) * w
        irs_null[i] = h / np.sum(h)
    null_idx = int(np.argmax(pts_kemar[0]))
    irs_null[null_idx] = 0.0
    d_null = MeasuredDirectivity(
        Rotation3D([0.0], "z"), GridSphere(cartesian_points=pts_kemar), irs_null, fs
    )
    # Query slightly offset from the null vertex so the null has > 0.5 weight alongside 2 nonzero neighbors
    p_null = pts_kemar[:, null_idx]
    q_near_null = p_null + np.array([0.0, 0.03, 0.02])
    q_near_null /= np.linalg.norm(q_near_null)
    _, v_nn, w_nn, tau_nn = d_null.get_min_phase_interpolation(q_near_null[None, :])
    assert null_idx in v_nn[0]
    assert (
        abs(float(tau_nn[0]) - 20.0) < 0.2
    ), f"Zero-IR null pulled onset delay toward 0: got {tau_nn[0]:.2f}"

    # 3. Stationary-hold RT causality + pose deduplication + pickle
    fs_rt = 16000
    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.2], materials=pra.Material(energy_absorption=0.3, scattering=0.4)
    )
    # Stationary on [0.0, 0.4 s], moves 1.5 m on [0.4, 0.8 s], stationary on [0.8, 1.0 s]
    tr_hold = Trajectory(
        times=[0.0, 0.4, 0.8, 1.0],
        positions=[
            [1.5, 2.0, 1.5],
            [1.5, 2.0, 1.5],
            [3.0, 2.0, 1.5],
            [3.0, 2.0, 1.5],
        ],
        interpolation="linear",
    )
    sim_rt = Simulator(
        geo,
        fs=fs_rt,
        ism=None,
        rt=RayTracingConfig(n_rays=800, receiver_radius=0.5, time_thres=0.2),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=100.0, rt_max_dist=0.6),
    )
    dyn_hold = sim_rt.compute_dynamic(
        Source(tr_hold), Microphone([4.5, 2.5, 1.5]), seed=99
    )
    anchors = dyn_hold.rt_anchor_times
    assert anchors is not None and len(anchors) >= 3
    # Pre-motion anchor inserted right at t = 0.4 s (end of stationary hold)
    assert np.isclose(anchors[0], 0.0, atol=1e-9)
    assert np.isclose(anchors[1], 0.4, atol=0.015)
    # Consecutive identical-pose anchors share the exact same RIR tensor (no extra RT)
    assert dyn_hold._rt_data is not None
    assert dyn_hold._rt_data.anchor_rirs[0] is dyn_hold._rt_data.anchor_rirs[1]

    # Output during [0.0, 0.4 s) must match pure convolution with anchor 0 bit-for-bit
    # (exact causality: zero premature drift and zero +3 dB coherent crossfade bump!)
    sig = np.random.default_rng(11).standard_normal(int(1.0 * fs_rt))
    y_hold = dyn_hold.render(sig)[0]
    h0 = dyn_hold._rt_data.anchor_rirs[0][0, 0]
    y_ref0 = fftconvolve(sig, h0)
    n_hold = int(round(anchors[1] * fs_rt))
    np.testing.assert_allclose(y_hold[:n_hold], y_ref0[:n_hold], atol=1e-12)

    # Pickling preserves identical-pose sharing & bit-exact output
    dyn_hold_p = pickle.loads(pickle.dumps(dyn_hold))
    assert dyn_hold_p._rt_data.anchor_rirs[0] is dyn_hold_p._rt_data.anchor_rirs[1]
    np.testing.assert_allclose(dyn_hold_p.render(sig)[0], y_hold, atol=1e-12)
