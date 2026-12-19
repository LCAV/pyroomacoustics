"""Comprehensive tests for PR 3A: Trajectory, DynamicConfig, C++ VDL, and dynamic early ISM."""

import copy
import pickle

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyroomacoustics as pra
from pyroomacoustics import (
    AnechoicGeometry,
    Cardioid,
    ColoredNoise,
    DiffuseNoise,
    DirectionVector,
    DynamicConfig,
    DynamicResult,
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    RealSphericalHarmonicsDirectivity,
    RenderResult,
    RIRConfig,
    RoomGeometry,
    Rotation3D,
    ShoeBoxGeometry,
    Simulator,
    Source,
    Trajectory,
    WhiteNoise,
    compute_dynamic,
)


def _inst_freq_hz(x: np.ndarray, fs: float, t0_s: float, t1_s: float) -> float:
    """Estimate dominant frequency of a narrowband tone in [t0_s, t1_s] via zero-padded FFT."""
    i0 = int(round(t0_s * fs))
    i1 = int(round(t1_s * fs))
    seg = x[i0:i1] * np.hanning(i1 - i0)
    n_fft = 1 << max(16, int(np.ceil(np.log2(len(seg) * 8))))
    spec = np.abs(np.fft.rfft(seg, n=n_fft))
    pk = int(np.argmax(spec))
    # Parabolic interpolation around peak bin
    if 0 < pk < len(spec) - 1:
        ym, y0, yp = (
            np.log(spec[pk - 1] + 1e-30),
            np.log(spec[pk] + 1e-30),
            np.log(spec[pk + 1] + 1e-30),
        )
        delta = 0.5 * (ym - yp) / (ym - 2.0 * y0 + yp)
    else:
        delta = 0.0
    return (pk + delta) * fs / n_fft


# ---------------------------------------------------------------------------
# 1. Trajectory unit tests
# ---------------------------------------------------------------------------


def test_trajectory_linear_cubic_slerp_and_helpers():
    """Verify linear/cubic interpolation, SLERP orientations, velocity, with_offset, and factories."""
    # Linear trajectory + orient_along_velocity
    tr = Trajectory.linear(
        [1.0, 2.0, 1.5], [5.0, 2.0, 1.5], duration=2.0, orient_along_velocity=True
    )
    assert tr.t_start == 0.0 and tr.t_end == 2.0 and tr.duration == 2.0
    assert not tr.is_static and tr.has_orientation
    np.testing.assert_allclose(tr.position_at(0.5), [2.0, 2.0, 1.5], atol=1e-12)
    np.testing.assert_allclose(tr.velocity_at(0.5), [2.0, 0.0, 0.0], atol=1e-12)
    # Clamping outside [t_start, t_end]
    np.testing.assert_allclose(tr.position_at(-1.0), [1.0, 2.0, 1.5], atol=1e-12)
    np.testing.assert_allclose(tr.position_at(5.0), [5.0, 2.0, 1.5], atol=1e-12)
    np.testing.assert_allclose(tr.velocity_at(5.0), [0.0, 0.0, 0.0], atol=1e-12)
    # Moving along +x -> identity rotation (+x forward)
    np.testing.assert_allclose(tr.rotation_at(1.0), np.eye(3), atol=1e-12)

    # SLERP orientation interpolation from 0 to 90 deg around z using Rotation3D sequence
    r0 = Rotation3D([0.0], "z", degrees=True)
    r1 = Rotation3D([90.0], "z", degrees=True)
    tr_rot = Trajectory(
        times=[0.0, 1.0],
        positions=[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        orientations=[r0, r1],
    )
    assert not tr_rot.is_static
    R_mid = tr_rot.rotation_at(0.5)
    expected_mid = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    np.testing.assert_allclose(R_mid, expected_mid, atol=1e-12)

    # with_offset on rotating trajectory traces exact circular arc
    tr_off = tr_rot.with_offset([0.5, 0.0, 0.0])
    p_mid = tr_off.position_at(0.5)
    np.testing.assert_allclose(
        p_mid,
        [1.0 + 0.5 * np.cos(np.pi / 4), 1.0 + 0.5 * np.sin(np.pi / 4), 1.0],
        atol=1e-4,
    )

    # Circular helper + cubic spline
    tr_circ = Trajectory.circular(
        [3.0, 3.0, 1.5], radius=1.0, duration=2.0, orient_tangent=True
    )
    p_q = tr_circ.position_at(0.5)  # quarter turn = +90 deg
    np.testing.assert_allclose(p_q, [3.0, 4.0, 1.5], atol=1e-3)
    # Tangent at +90 deg is (-1, 0, 0)
    np.testing.assert_allclose(
        tr_circ.rotation_at(0.5)[:, 0], [-1.0, 0.0, 0.0], atol=1e-2
    )

    # from_callable helper
    tr_fn = Trajectory.from_callable(
        lambda t: [1.0 + 0.5 * t, 2.0 + 0.25 * t**2, 1.5],
        duration=1.0,
        ori_fn=lambda t: Rotation.from_euler("z", 90.0 * t, degrees=True),
        dt=0.05,
    )
    np.testing.assert_allclose(tr_fn.position_at(0.4), [1.2, 2.04, 1.5], atol=1e-5)
    np.testing.assert_allclose(tr_fn.velocity_at(0.4), [0.5, 0.2, 0.0], atol=1e-4)

    # Pickle / deepcopy / equality / hashing
    tr_p = pickle.loads(pickle.dumps(tr_rot))
    tr_c = copy.deepcopy(tr_rot)
    assert tr_p == tr_rot and tr_c == tr_rot
    assert hash(tr_p) == hash(tr_rot)
    np.testing.assert_allclose(tr_p.rotation_at(0.5), R_mid, atol=1e-12)

    # outside="raise"
    tr_strict = Trajectory([0.0, 1.0], [[0, 0, 0], [1, 0, 0]], outside="raise")
    with pytest.raises(ValueError, match="outside trajectory range"):
        tr_strict.position_at(1.5)


def test_trajectory_and_config_validation():
    """Verify strict validation errors on Trajectory, DynamicConfig, and static compute_rir guard."""
    with pytest.raises(ValueError, match="strictly increasing"):
        Trajectory([0.0, 0.0], [[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="shape"):
        Trajectory([0.0, 1.0], [[0, 0]])
    with pytest.raises(ValueError, match="proper orthogonal"):
        Trajectory(
            [0.0],
            [[0, 0, 0]],
            orientations=np.array([[[-1, 0, 0], [0, 1, 0], [0, 0, 1]]]),
        )
    with pytest.raises(ValueError, match="even integer >= 4"):
        DynamicConfig(vdl_taps=15)
    with pytest.raises(TypeError, match="even integer >= 4"):
        DynamicConfig(vdl_taps=True)
    with pytest.raises(ValueError, match="update_rate"):
        DynamicConfig(update_rate=0.0)

    # compute_rir rejects Trajectory transducers with a helpful TypeError
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.2))
    sim = Simulator(geo, fs=16000)
    tr = Trajectory.linear([1.0, 1.0, 1.5], [2.0, 1.0, 1.5], duration=0.5)
    with pytest.raises(TypeError, match="compute_dynamic"):
        sim.compute_rir(Source(tr), Microphone([4.0, 3.0, 1.5]))
    with pytest.raises(TypeError, match="compute_dynamic"):
        sim.compute_rir(Source([1.0, 1.0, 1.5]), Microphone(tr))


# ---------------------------------------------------------------------------
# 2. C++ libroom.vdl_render unit tests
# ---------------------------------------------------------------------------


def test_cpp_vdl_render_fractional_delay_doppler_and_determinism():
    """Verify C++ vdl_render fractional accuracy, zero-gain skip, and bit-exact threading."""
    fs = 16000.0
    n_in = 8000
    t = np.arange(n_in) / fs
    f0 = 1000.0
    sig = np.sin(2.0 * np.pi * f0 * t)[None, :]  # (1, n_in)

    # Constant fractional delay of 17.35 samples with gain 0.5
    n_frames = 101
    hop = 80.0
    delays = np.full((1, n_frames), 17.35, dtype=np.float64)
    gains = np.full((1, n_frames), 0.5, dtype=np.float64)
    out1 = np.zeros(n_in, dtype=np.float64)
    pra.libroom.vdl_render(
        sig, np.array([0], dtype=np.int32), delays, gains, hop, out1, 16, 1024, 1
    )
    expected = 0.5 * np.sin(2.0 * np.pi * f0 * (t - 17.35 / fs))
    # Compare interior well away from causal start/end edges
    np.testing.assert_allclose(out1[100:-100], expected[100:-100], atol=1e-4)

    # Multi-path + time-varying delay ramp: bit-for-bit identical across num_threads=1, 2, 4
    n_paths = 32
    rng = np.random.default_rng(7)
    d_paths = np.linspace(10.0, 40.0, n_frames)[None, :] + rng.uniform(
        0.0, 20.0, (n_paths, 1)
    )
    g_paths = rng.uniform(0.0, 0.2, (n_paths, n_frames))
    g_paths[::4, :] = 0.0  # exercise zero-gain fast skip
    sig_idx = np.zeros(n_paths, dtype=np.int32)

    ref = np.zeros(n_in + 100, dtype=np.float64)
    pra.libroom.vdl_render(sig, sig_idx, d_paths, g_paths, hop, ref, 16, 1024, 1)
    assert np.any(ref != 0.0)
    for nt in (2, 4):
        out_nt = np.zeros_like(ref)
        pra.libroom.vdl_render(
            sig, sig_idx, d_paths, g_paths, hop, out_nt, 16, 1024, nt
        )
        np.testing.assert_array_equal(out_nt, ref)


# ---------------------------------------------------------------------------
# 3. Static-trajectory parity vs compute_rir()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("multiband", [False, True])
@pytest.mark.parametrize("air_abs", [False, True])
def test_dynamic_static_trajectory_parity_shoebox(multiband, air_abs):
    """Constant-position Trajectory in compute_dynamic() matches static compute_rir()."""
    fs = 16000
    if multiband:
        mat = pra.make_materials(
            west={
                "coeffs": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            east={
                "coeffs": [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            south={
                "coeffs": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            north={
                "coeffs": [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            floor={
                "coeffs": [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            ceiling={
                "coeffs": [0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
        )
    else:
        mat = pra.make_materials(
            west=0.10, east=0.45, south=0.20, north=0.60, floor=0.35, ceiling=0.05
        )

    geo = ShoeBoxGeometry([6.0, 5.0, 3.2], materials=mat)
    sim = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=air_abs),
        ism=ISMConfig(max_order=2),
        rt=None,
        rir=RIRConfig(hpf_enable=False, min_phase=False),
        num_threads=2,
    )

    src_pos = [1.4, 1.6, 1.5]
    mic_pos = [4.3, 3.4, 1.7]
    d_mic = Cardioid(DirectionVector(azimuth=30, colatitude=90, degrees=True))
    d_src = Cardioid(DirectionVector(azimuth=-45, colatitude=90, degrees=True))

    # Bandlimited test signal (well below Nyquist so sinc LUTs match closely)
    n_sig = 4000
    t = np.arange(n_sig) / fs
    sig = (
        np.sin(2.0 * np.pi * 440.0 * t)
        + 0.6 * np.sin(2.0 * np.pi * 1320.0 * t)
        + 0.4 * np.sin(2.0 * np.pi * 2800.0 * t)
    ) * np.hanning(n_sig)

    static_rir = sim.compute_rir(
        Source(src_pos, directivity=d_src),
        Microphone(mic_pos, directivity=d_mic),
    )
    y_static = static_rir.render(sig)[0]
    # Static compute_rir shifts by fdl // 2 samples
    fdl2 = sim.rir.frac_delay_length // 2
    y_static_aligned = y_static[fdl2:]

    dyn = sim.compute_dynamic(
        Source(Trajectory([0.0, 0.3], [src_pos, src_pos]), directivity=d_src),
        Microphone(Trajectory([0.0, 0.3], [mic_pos, mic_pos]), directivity=d_mic),
        duration=0.3,
    )
    y_dyn = dyn.render(sig)[0]

    n_cmp = min(len(y_static_aligned), len(y_dyn))
    rel_err = np.linalg.norm(y_dyn[:n_cmp] - y_static_aligned[:n_cmp]) / np.linalg.norm(
        y_static_aligned[:n_cmp]
    )
    assert (
        rel_err < 0.01
    ), f"Static parity mismatch (multiband={multiband}, air={air_abs}): {rel_err:.4f}"


def test_dynamic_static_trajectory_parity_general_nonconvex():
    """Static Trajectory in general non-convex RoomGeometry matches static compute_rir()."""
    fs = 16000
    corners = np.array(
        [[0.0, 0.0], [6.0, 0.0], [6.0, 3.0], [3.0, 3.0], [3.0, 6.0], [0.0, 6.0]]
    )
    geo = RoomGeometry.from_floorplan(corners, height=3.0, materials=pra.Material(0.25))
    sim = Simulator(
        geo,
        fs=fs,
        ism=ISMConfig(max_order=2),
        rt=None,
        rir=RIRConfig(hpf_enable=False, min_phase=False),
        num_threads=2,
    )
    src_pos = [1.2, 1.4, 1.5]
    mic_pos = [4.8, 1.8, 1.6]
    d_mic = Cardioid(DirectionVector(azimuth=150, colatitude=90, degrees=True))
    d_src = Cardioid(DirectionVector(azimuth=20, colatitude=90, degrees=True))

    n_sig = 3200
    t = np.arange(n_sig) / fs
    sig = (
        np.sin(2.0 * np.pi * 500.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1500.0 * t)
    ) * np.hanning(n_sig)

    y_static = sim.compute_rir(
        Source(src_pos, directivity=d_src), Microphone(mic_pos, directivity=d_mic)
    ).render(sig)[0][sim.rir.frac_delay_length // 2 :]

    dyn = pra.compute_dynamic(
        geo,
        Source(Trajectory([0.0, 0.25], [src_pos, src_pos]), directivity=d_src),
        Microphone(Trajectory([0.0, 0.25], [mic_pos, mic_pos]), directivity=d_mic),
        fs=fs,
        ism=ISMConfig(max_order=2),
        rt=None,
        rir=RIRConfig(hpf_enable=False, min_phase=False),
        num_threads=2,
    )
    y_dyn = dyn.render(sig)[0]
    n_cmp = min(len(y_static), len(y_dyn))
    rel_err = np.linalg.norm(y_dyn[:n_cmp] - y_static[:n_cmp]) / np.linalg.norm(
        y_static[:n_cmp]
    )
    assert rel_err < 0.01, f"General room static parity mismatch: {rel_err:.4f}"


# ---------------------------------------------------------------------------
# 4. Exact analytical Doppler shift (moving source, moving mic, reflected path)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("speed", [3.0, 30.0])
def test_exact_doppler_moving_source_retarded_time(speed):
    """Moving source (slow 3 m/s and fast 30 m/s) achieves exact retarded-time Doppler shift."""
    fs = 48000
    c = 343.0
    f0 = 2000.0
    dur = 0.5
    n_sig = int(dur * fs)
    sig = np.sin(2.0 * np.pi * f0 * np.arange(n_sig) / fs)

    # Source moves strictly along +x directly toward mic at x = 25 m
    geo = AnechoicGeometry()
    tr_src = Trajectory.linear(
        [2.0, 0.0, 0.0], [2.0 + speed * dur, 0.0, 0.0], duration=dur
    )
    dyn = compute_dynamic(
        geo,
        Source(tr_src),
        Microphone([25.0, 0.0, 0.0]),
        fs=fs,
        medium=Medium(c=c, air_absorption=False),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=200.0, retarded_time_iters=3),
    )
    y = dyn.render(sig)[0]

    # Exact approaching Doppler frequency: f_obs = f0 * c / (c - v_s)
    f_expected = f0 * c / (c - speed)
    f_meas = _inst_freq_hz(y, fs, 0.15, 0.40)
    assert (
        abs(f_meas - f_expected) < 1.5
    ), f"v_s={speed} m/s: measured {f_meas:.2f} Hz vs exact {f_expected:.2f} Hz"

    # Receding source (moving away along -x): f_obs = f0 * c / (c + v_s)
    tr_rec = Trajectory.linear(
        [25.0, 0.0, 0.0], [25.0 + speed * dur, 0.0, 0.0], duration=dur
    )
    dyn_rec = compute_dynamic(
        geo,
        Source(tr_rec),
        Microphone([2.0, 0.0, 0.0]),
        fs=fs,
        medium=Medium(c=c, air_absorption=False),
        rir=RIRConfig(hpf_enable=False),
    )
    y_rec = dyn_rec.render(sig)[0]
    f_exp_rec = f0 * c / (c + speed)
    f_meas_rec = _inst_freq_hz(y_rec, fs, 0.15, 0.40)
    assert (
        abs(f_meas_rec - f_exp_rec) < 1.5
    ), f"Receding v_s={speed} m/s: measured {f_meas_rec:.2f} Hz vs exact {f_exp_rec:.2f} Hz"


def test_exact_doppler_moving_receiver_and_wall_reflection():
    """Moving receiver and 1st-order wall reflection both produce exact Doppler shifts."""
    fs = 48000
    c = 343.0
    f0 = 2000.0
    dur = 0.4
    n_sig = int(dur * fs)
    sig = np.sin(2.0 * np.pi * f0 * np.arange(n_sig) / fs)

    # Approaching receiver at v_r = 20 m/s -> f_obs = f0 * (c + v_r) / c
    v_r = 20.0
    geo = AnechoicGeometry()
    tr_mic = Trajectory.linear(
        [20.0, 0.0, 0.0], [20.0 - v_r * dur, 0.0, 0.0], duration=dur
    )
    dyn = compute_dynamic(
        geo,
        Source([1.0, 0.0, 0.0]),
        Microphone(tr_mic),
        fs=fs,
        medium=Medium(c=c, air_absorption=False),
        rir=RIRConfig(hpf_enable=False),
    )
    y = dyn.render(sig)[0]
    f_expected = f0 * (c + v_r) / c
    f_meas = _inst_freq_hz(y, fs, 0.12, 0.35)
    assert abs(f_meas - f_expected) < 1.5

    # In a ShoeBox, moving receiver along +x with max_order=1 creates both approaching
    # (from east wall image) and receding (from direct & west wall image) components!
    box = ShoeBoxGeometry([14.0, 6.0, 4.0], materials=pra.Material(0.1))
    tr_m2 = Trajectory.linear(
        [4.0, 3.0, 2.0], [4.0 + 10.0 * dur, 3.0, 2.0], duration=dur
    )
    dyn_box = compute_dynamic(
        box,
        Source([2.0, 3.0, 2.0]),
        Microphone(tr_m2),
        fs=fs,
        medium=Medium(c=c, air_absorption=False),
        ism=ISMConfig(max_order=1),
        rir=RIRConfig(hpf_enable=False),
    )
    y_box = dyn_box.render(sig)[0]
    # Check spectrum has distinct peaks near both f0*(c - 10)/c (direct, ~1941.7 Hz)
    # and f0*(c + 10)/c (east-wall reflection, ~2058.3 Hz)!
    seg = y_box[int(0.12 * fs) : int(0.35 * fs)] * np.hanning(int(0.23 * fs))
    n_fft = 65536
    spec = np.abs(np.fft.rfft(seg, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    f_recede = f0 * (c - 10.0) / c
    f_approach = f0 * (c + 10.0) / c
    p_rec = spec[np.argmin(np.abs(freqs - f_recede))]
    p_app = spec[np.argmin(np.abs(freqs - f_approach))]
    p_mid = spec[np.argmin(np.abs(freqs - f0))]
    assert p_rec > 5.0 * p_mid and p_app > 2.0 * p_mid


# ---------------------------------------------------------------------------
# 5. Non-convex room occlusion gating, rotating directivity, arrays, Noise
# ---------------------------------------------------------------------------


def test_nonconvex_occlusion_gating_smooth_transition():
    """Moving receiver walking around an L-room corner smoothly gates direct-path visibility."""
    fs = 16000
    l_corners = [
        [0.0, 0.0],
        [6.0, 0.0],
        [6.0, 2.5],
        [2.5, 2.5],
        [2.5, 6.0],
        [0.0, 6.0],
    ]
    geo = RoomGeometry.from_floorplan(
        l_corners, height=3.0, materials=pra.Material(0.2)
    )
    # Source in lower-right wing (5.0, 1.0); mic moves from visible (1.5, 1.5) to occluded (1.5, 5.0)
    tr_mic = Trajectory.linear([1.5, 1.5, 1.5], [1.5, 5.0, 1.5], duration=0.6)
    sim = Simulator(
        geo,
        fs=fs,
        ism=ISMConfig(max_order=0),  # direct path only to isolate occlusion transition
        rt=None,
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=200.0, visibility_fade_time=0.02),
        num_threads=2,
    )
    dyn = sim.compute_dynamic(Source([5.0, 1.0, 1.5]), Microphone(tr_mic))
    sig = np.sin(2.0 * np.pi * 500.0 * np.arange(int(0.6 * fs)) / fs)
    y = dyn.render(sig)[0]

    assert np.all(np.isfinite(y))
    rms_early = float(np.sqrt(np.mean(y[int(0.05 * fs) : int(0.15 * fs)] ** 2)))
    rms_late = float(np.sqrt(np.mean(y[int(0.45 * fs) : int(0.55 * fs)] ** 2)))
    assert rms_early > 0.05
    assert rms_late < 1e-6  # completely occluded behind the L-corner

    # Also verify max_order=2 in the same non-convex room produces smooth reflected energy
    # even when the direct path is occluded!
    sim2 = Simulator(
        geo,
        fs=fs,
        ism=ISMConfig(max_order=2),
        rt=None,
        rir=RIRConfig(hpf_enable=False),
        num_threads=2,
    )
    dyn2 = sim2.compute_dynamic(Source([5.0, 1.0, 1.5]), Microphone(tr_mic))
    y2 = dyn2.render(sig)[0]
    rms_late_refl = float(np.sqrt(np.mean(y2[int(0.45 * fs) : int(0.55 * fs)] ** 2)))
    assert rms_late_refl > 1e-3

    # Determinism across num_threads=1 vs 4
    y2_t1 = dyn2.render(sig, num_threads=1)
    y2_t4 = dyn2.render(sig, num_threads=4)
    np.testing.assert_array_equal(y2_t1, y2_t4)


def test_rotating_directivity_rigid_array_noise_and_pickle():
    """Verify rotating Cardioid/SH directivity, rigid array with_offset, Noise, and pickle."""
    fs = 16000
    geo = AnechoicGeometry()
    # Mic at [3, 0, 0] rotates 180 deg around z from facing -x (toward source at [0,0,0])
    # to facing +x (away from source -> Cardioid null!).
    r0 = Rotation.from_euler("z", 180.0, degrees=True)
    r1 = Rotation.from_euler("z", 0.0, degrees=True)
    tr_head = Trajectory(
        times=[0.0, 0.5],
        positions=[[3.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        orientations=Rotation.concatenate([r0, r1]),
    )
    # Cardioid oriented along body +x -> at t=0 points -x (gain=1.0), at t=0.5 points +x (gain=0.0)
    card_front = Cardioid(DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True))
    sh_y = RealSphericalHarmonicsDirectivity(m=1, n=1)

    mics = [
        Microphone(tr_head, directivity=[card_front, sh_y]),
        Microphone(tr_head.with_offset([0.0, 0.1, 0.0])),
    ]
    sim = Simulator(geo, fs=fs, rir=RIRConfig(hpf_enable=False))
    dyn = sim.compute_dynamic(Source([0.0, 0.0, 0.0]), mics)
    assert dyn.n_mics == 3 and dyn.mic_channel_counts == (2, 1)

    sig = np.sin(2.0 * np.pi * 600.0 * np.arange(int(0.5 * fs)) / fs)
    res = dyn.render(sig, noise=WhiteNoise(snr=20.0), seed=42, return_details=True)
    assert isinstance(res, RenderResult)
    assert res.premix.shape == (1, 3, res.mix.shape[1])
    assert res.mix.shape == (3, res.premix.shape[2])
    assert res.noise is not None
    # Verify add_noise and generate_noise parity with RIRResult
    noisy_manual, n_manual = dyn.add_noise(
        res.clean_mix, WhiteNoise(snr=20.0), seed=42, return_noise=True
    )
    np.testing.assert_allclose(noisy_manual, res.mix)
    np.testing.assert_allclose(n_manual, res.noise)

    # Static microphones + moving source DOES support DiffuseNoise
    tr_src = Trajectory.linear([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], duration=0.2)
    dyn_static_mics = sim.compute_dynamic(
        Source(tr_src),
        [Microphone([0.0, 0.0, 0.0]), Microphone([0.0, 0.1, 0.0])],
    )
    assert dyn_static_mics.mic_positions is not None
    y_diff = dyn_static_mics.render(
        sig[: int(0.2 * fs)], noise=DiffuseNoise(snr=15.0), seed=9
    )
    assert y_diff.shape[0] == 2

    # compute_rir rejects moving transducers with clear TypeError
    with pytest.raises(TypeError, match="compute_dynamic"):
        sim.compute_rir(Source(tr_src), Microphone([0.0, 0.0, 0.0]))
    with pytest.raises(TypeError, match="compute_dynamic"):
        sim.compute_rir(Source([0.0, 0.0, 0.0]), Microphone(tr_head))

    # Channel 0 (rotating cardioid): loud near t=0.05s, null near t=0.49s
    ch0 = res.clean_mix[0]
    rms_start = float(np.sqrt(np.mean(ch0[int(0.03 * fs) : int(0.08 * fs)] ** 2)))
    rms_end = float(np.sqrt(np.mean(ch0[int(0.46 * fs) : int(0.50 * fs)] ** 2)))
    assert rms_start > 10.0 * rms_end

    # ColoredNoise works on moving mics; DiffuseNoise cleanly raises NotImplementedError
    res_col = dyn.render(sig, noise=ColoredNoise(beta=1.0, snr=15.0), seed=7)
    assert res_col.shape == res.mix.shape
    with pytest.raises(NotImplementedError, match="static microphone positions"):
        dyn.render(sig, noise=DiffuseNoise(snr=15.0), seed=7)

    # Signal exceeding DynamicResult.duration raises ValueError
    with pytest.raises(ValueError, match="exceeds DynamicResult.duration"):
        dyn.render(np.ones(int(0.6 * fs)))

    # Pickle round-trip of DynamicResult reproduces identical render output
    dyn_p = pickle.loads(pickle.dumps(dyn))
    np.testing.assert_array_equal(dyn_p.render(sig), res.clean_mix)


def test_pr3a_explicit_not_implemented_guards():
    """PR 3A cleanly raises NotImplementedError for dynamic RT and MeasuredDirectivity."""
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.2))
    sim_rt = Simulator(
        geo,
        fs=16000,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=200),
    )
    assert isinstance(sim_rt.dynamic, DynamicConfig)
    tr = Trajectory.linear([1.0, 1.0, 1.5], [2.0, 1.0, 1.5], duration=0.2)
    with pytest.raises(NotImplementedError, match="PR 3B"):
        sim_rt.compute_dynamic(Source(tr), Microphone([3.5, 2.5, 1.5]))

    # Multi-tap impulse-response directivity guard (PR 3B)
    class _DummyIRDirectivity(pra.Directivity):
        is_impulse_response = True
        filter_len_ir = 64

        def get_response(self, azimuth, colatitude=None, magnitude=False, degrees=True):
            return np.zeros((len(azimuth), 64))

        def get_response_cartesian(self, directions):
            return np.zeros((len(directions), 64))

        def sample_rays(self, n_rays, rng=None):
            return np.zeros((n_rays, 3)), np.ones(n_rays)

    sim_ism = Simulator(geo, fs=16000, ism=ISMConfig(max_order=1), rt=None)
    with pytest.raises(NotImplementedError, match="PR 3B"):
        sim_ism.compute_dynamic(
            Source(tr, directivity=_DummyIRDirectivity()),
            Microphone([3.5, 2.5, 1.5]),
        )
    with pytest.raises(NotImplementedError, match="PR 3B"):
        sim_ism.compute_dynamic(
            Source(tr),
            Microphone([3.5, 2.5, 1.5], directivity=_DummyIRDirectivity()),
        )


def test_vdl_render_frame_boundaries_determinism_and_safety():
    """Verify zero dropped samples & thread invariance on tricky hop_samples and extreme values."""
    # 1. Exact integer hop = 735.0 (44100/60) where 735*(1/735) < 1.0 in float64,
    #    and non-integer hop = 16000/240 = 66.666...
    n_in = 4000
    n_out = 4000
    sig = np.ones((1, n_in), dtype=np.float64)
    sig_idx = np.zeros(1, dtype=np.int32)

    for hop_samples in (735.0, 16000.0 / 240.0, 13.3):
        n_frames = int(np.ceil(n_out / hop_samples)) + 2
        delays = np.full((1, n_frames), 10.25, dtype=np.float64)
        gains = np.ones((1, n_frames), dtype=np.float64)

        out_t1 = np.zeros(n_out, dtype=np.float64)
        pra.libroom.vdl_render(
            sig, sig_idx, delays, gains, hop_samples, out_t1, 16, 1024, 1
        )

        # Every interior sample must be ~1.0 (no zero-dropped clicks at frame boundaries!)
        assert np.min(out_t1[30 : n_in - 30]) > 0.999

        for nt in (2, 4, 7):
            out_tn = np.zeros(n_out, dtype=np.float64)
            pra.libroom.vdl_render(
                sig, sig_idx, delays, gains, hop_samples, out_tn, 16, 1024, nt
            )
            np.testing.assert_array_equal(out_t1, out_tn)

    # 2. n_frames == 1 edge case
    out_single = np.zeros(200, dtype=np.float64)
    pra.libroom.vdl_render(
        sig[:, :200].copy(),
        sig_idx,
        np.array([[5.5]], dtype=np.float64),
        np.array([[0.5]], dtype=np.float64),
        50.0,
        out_single,
        16,
        1024,
        2,
    )
    assert np.allclose(out_single[20:180], 0.5, atol=1e-3)

    # 3. Extreme finite delays don't overflow/crash; NaN/Inf delays or gains raise RuntimeError
    out_ext = np.zeros(128, dtype=np.float64)
    pra.libroom.vdl_render(
        sig[:, :128].copy(),
        sig_idx,
        np.array([[1e30, -1e30]], dtype=np.float64),
        np.array([[1.0, 1.0]], dtype=np.float64),
        64.0,
        out_ext,
        16,
        1024,
        1,
    )
    assert np.all(np.isfinite(out_ext))

    with pytest.raises(RuntimeError, match="finite"):
        pra.libroom.vdl_render(
            sig[:, :64].copy(),
            sig_idx,
            np.array([[np.nan, 1.0]], dtype=np.float64),
            np.array([[1.0, 1.0]], dtype=np.float64),
            32.0,
            np.zeros(64, dtype=np.float64),
            16,
            1024,
            1,
        )
    with pytest.raises(RuntimeError, match="finite"):
        pra.libroom.vdl_render(
            sig[:, :64].copy(),
            sig_idx,
            np.array([[1.0, 1.0]], dtype=np.float64),
            np.array([[np.inf, 1.0]], dtype=np.float64),
            32.0,
            np.zeros(64, dtype=np.float64),
            16,
            1024,
            1,
        )


def test_review_regressions_trajectory_rotating_source_multisource_and_bounds():
    """Cover review fixes: orientation checks, outside='raise', rotating source,
    multi-source + None + delays, min_phase + chunked air absorption, Omnidirectional+DiffuseNoise,
    out-of-room mic masking, cubic overshoot, and ring-out Doppler continuity."""
    # 1. Non-orthogonal (3, 3) matrix rejected
    with pytest.raises(ValueError, match="proper orthogonal"):
        Trajectory([0.0, 1.0], [[0, 0, 0], [1, 0, 0]], orientations=2.0 * np.eye(3))

    # 2. Right-handed axis='y' circular trajectory: e_y x r(0) == tangent(0)
    tr_y = Trajectory.circular(
        [0.0, 0.0, 0.0], radius=1.0, duration=1.0, axis="y", orient_tangent=True
    )
    r0 = tr_y.position_at(0.0)
    v0 = tr_y.velocity_at(0.0)
    expected_v0_dir = np.cross([0.0, 1.0, 0.0], r0)
    assert np.dot(v0 / np.linalg.norm(v0), expected_v0_dir) > 0.99

    # 3. Quaternion __eq__ / __hash__ consistency & sign stability near zero components
    q_pos = np.array([[1.5e-12, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    q_neg = np.array([[-1.5e-12, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    tr_q1 = Trajectory([0.0, 1.0], [[0, 0, 0], [0, 0, 0]], orientations=q_pos)
    tr_q2 = Trajectory([0.0, 1.0], [[0, 0, 0], [0, 0, 0]], orientations=q_neg)
    assert tr_q1.is_static and tr_q2.is_static
    assert tr_q1 == Trajectory([0.0, 1.0], [[0, 0, 0], [0, 0, 0]], orientations=-q_pos)
    assert hash(tr_q1) == hash(
        Trajectory([0.0, 1.0], [[0, 0, 0], [0, 0, 0]], orientations=-q_pos)
    )

    # 4. outside='raise' works cleanly inside compute_dynamic() + rotating source directivity
    fs = 16000
    r_toward = Rotation.from_euler("z", 0.0, degrees=True)
    r_away = Rotation.from_euler("z", 180.0, degrees=True)
    tr_rot_src = Trajectory(
        times=[0.0, 0.37],  # non-integer duration * update_rate!
        positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        orientations=Rotation.concatenate([r_toward, r_away]),
        outside="raise",
    )
    card_x = Cardioid(DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True))
    sim_an = Simulator(AnechoicGeometry(), fs=fs, rir=RIRConfig(hpf_enable=False))
    dyn_rot_src = sim_an.compute_dynamic(
        Source(tr_rot_src, directivity=card_x),
        Microphone([3.0, 0.0, 0.0], directivity=pra.Omnidirectional()),
    )
    sig = np.sin(2.0 * np.pi * 600.0 * np.arange(int(0.37 * fs)) / fs)
    y_rot = dyn_rot_src.render(sig)[0]
    rms_early = float(np.sqrt(np.mean(y_rot[int(0.03 * fs) : int(0.08 * fs)] ** 2)))
    rms_late = float(np.sqrt(np.mean(y_rot[int(0.32 * fs) : int(0.36 * fs)] ** 2)))
    assert rms_early > 10.0 * rms_late

    # Omnidirectional() directivity must NOT block DiffuseNoise
    assert not dyn_rot_src.has_directional_mics
    y_omni_diff = dyn_rot_src.render(sig, noise=DiffuseNoise(snr=20.0), seed=5)
    assert y_omni_diff.shape == (1, y_rot.shape[0])

    # 5. Multi-source + None silent source + non-zero delays + slicing helpers
    dyn_multi = sim_an.compute_dynamic(
        [Source([1.0, 0.0, 0.0]), Source([2.0, 0.0, 0.0])],
        [Microphone([0.0, 0.0, 0.0]), Microphone([0.0, 0.5, 0.0])],
        duration=0.2,
    )
    assert dyn_multi.source_channel_slice(1) == slice(1, 2)
    assert dyn_multi.mic_channel_slice(0) == slice(0, 1)
    s0 = np.sin(2.0 * np.pi * 500.0 * np.arange(800) / fs)
    premix_m = dyn_multi.convolve([s0, None], delays=[0.05, 0.0])
    assert premix_m.shape[0] == 2 and premix_m.shape[1] == 2
    assert np.all(premix_m[1] == 0.0)
    assert (
        np.max(np.abs(premix_m[0, 0, :750])) < 1e-6
    )  # silent before 0.05s onset delay
    assert np.max(np.abs(premix_m[0, 0, 850:1500])) > 0.1

    # 6. min_phase=True multiband + air_absorption=True chunked filter path (> 16 unique filters)
    mat_mb = pra.Material(
        {
            "coeffs": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        }
    )
    geo_sb = ShoeBoxGeometry([6.0, 5.0, 3.2], materials=mat_mb)
    sim_mp = Simulator(
        geo_sb,
        fs=fs,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=3),  # 63 paths -> >16 unique air-abs filters!
        rt=None,
        rir=RIRConfig(hpf_enable=False, min_phase=True),
        num_threads=2,
    )
    t_s = np.arange(2000) / fs
    sig_bl = np.sin(2.0 * np.pi * 600.0 * t_s) * np.hanning(2000)
    # Use 1-tap SH(0, 0) so static compute_ism_rir takes the min_phase=True synthesis path too.
    sh0 = RealSphericalHarmonicsDirectivity(m=0, n=0)
    y_mp_st = sim_mp.compute_rir(
        Source([1.5, 1.5, 1.5]), Microphone([4.5, 3.5, 1.6], directivity=sh0)
    ).render(sig_bl)[0][sim_mp.rir.frac_delay_length // 2 :]
    dyn_mp = sim_mp.compute_dynamic(
        Source(Trajectory([0.0, 0.2], [[1.5, 1.5, 1.5], [1.5, 1.5, 1.5]])),
        Microphone([4.5, 3.5, 1.6], directivity=sh0),
    )
    assert dyn_mp._ism_pairs[0][0].path_filters.shape[0] > 16
    y_mp_dy = dyn_mp.render(sig_bl)[0]
    n_c = min(len(y_mp_st), len(y_mp_dy))
    assert (
        np.linalg.norm(y_mp_dy[:n_c] - y_mp_st[:n_c]) / np.linalg.norm(y_mp_st[:n_c])
        < 0.02
    )

    # 7. Out-of-room microphone produces silence; cubic spline source overshoot raises ValueError
    dyn_oob_mic = sim_mp.compute_dynamic(
        Source([1.5, 1.5, 1.5]),
        Microphone([10.0, 10.0, 10.0]),
        duration=0.1,
    )
    assert np.all(dyn_oob_mic.render(sig_bl[:1000]) == 0.0)

    tr_overshoot = Trajectory(
        times=[0.0, 0.1, 0.2, 0.3],
        positions=[
            [0.05, 2.0, 1.5],
            [0.05, 2.0, 1.5],
            [5.9, 2.0, 1.5],
            [0.05, 2.0, 1.5],
        ],
        interpolation="cubic",
    )
    with pytest.raises(ValueError, match="leaves the room"):
        sim_mp.compute_dynamic(Source(tr_overshoot), Microphone([3.0, 2.5, 1.5]))

    # 8. Moving-source ring-out keeps Doppler shift past t = duration
    fs_d = 48000
    c = 343.0
    v = 30.0
    dur = 0.2
    # Source moves toward mic at x=30m -> propagation delay ~0.07s past duration=0.2s!
    tr_ring = Trajectory.linear([0.0, 0.0, 0.0], [v * dur, 0.0, 0.0], duration=dur)
    sim_ring = Simulator(
        AnechoicGeometry(), fs=fs_d, medium=Medium(c=c), rir=RIRConfig(hpf_enable=False)
    )
    dyn_ring = sim_ring.compute_dynamic(Source(tr_ring), Microphone([30.0, 0.0, 0.0]))
    f0 = 1000.0
    sig_ring = np.sin(2.0 * np.pi * f0 * np.arange(int(dur * fs_d)) / fs_d)
    y_ring = dyn_ring.render(sig_ring)[0]
    # Inspect signal arriving STRICTLY during ring-out (t in [0.215, 0.260] s > duration=0.2s)
    seg_ring = y_ring[int(0.215 * fs_d) : int(0.260 * fs_d)]
    win_r = seg_ring * np.hanning(len(seg_ring))
    n_fft = 1 << 17
    spec_r = np.abs(np.fft.rfft(win_r, n=n_fft))
    f_ring = np.fft.rfftfreq(n_fft, d=1.0 / fs_d)[int(np.argmax(spec_r))]
    f_expected = f0 * c / (c - v)
    assert (
        abs(f_ring - f_expected) < 5.0
    ), f"Ring-out Doppler froze: {f_ring:.1f} vs {f_expected:.1f}"


def test_second_pass_review_regressions():
    """Cover second-pass review fixes: linear-phase impulse pre-ringing, static-vs-moving
    transducer equality, caller array writeability, with_offset n_samples validation,
    ShoeBox OOB short-circuit, empty signal + delay, and vdl_render buffer/bounds checks.
    """
    # 1. Linear-phase multiband impulse at t=0 preserves left-half pre-ringing
    fs = 16000
    mat_mb = pra.Material(
        {
            "coeffs": [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        }
    )
    geo = ShoeBoxGeometry([14.0, 12.0, 6.0], materials=mat_mb)
    sim = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=2),
        rt=None,
        rir=RIRConfig(hpf_enable=False, min_phase=False),
        num_threads=2,
    )
    # Distance = 8.0 m -> delay ~ 373 samples > trim (256 samples): full symmetric pre-ringing is causal!
    src_p = [2.0, 5.0, 2.5]
    mic_p = [10.0, 5.0, 2.5]
    imp = np.zeros(1024, dtype=np.float64)
    imp[0] = 1.0

    y_st = sim.compute_rir(Source(src_p), Microphone(mic_p)).render(imp)[0][
        sim.rir.frac_delay_length // 2 :
    ]
    dyn = sim.compute_dynamic(
        Source(Trajectory([0.0, 0.1], [src_p, src_p])),
        Microphone(mic_p),
    )
    y_dy = dyn.render(imp)[0]
    n_c = min(len(y_st), len(y_dy))
    # Compare low-pass-filtered impulse responses (below 0.85 * Nyquist where 16-tap Kaiser matches 81-tap Hann)
    from scipy.signal import butter, sosfilt

    sos_lp = butter(4, 0.75, output="sos")
    y_st_lp = sosfilt(sos_lp, y_st[:n_c])
    y_dy_lp = sosfilt(sos_lp, y_dy[:n_c])
    rel_err = np.linalg.norm(y_dy_lp - y_st_lp) / np.linalg.norm(y_st_lp)
    assert rel_err < 0.02, f"Linear-phase impulse pre-ringing mismatch: {rel_err:.4f}"

    # 2. Static vs moving Source / Microphone equality must not raise ValueError
    tr = Trajectory.linear([1.0, 1.0, 1.5], [2.0, 1.0, 1.5], duration=0.2)
    s_static, s_moving = Source([1.0, 1.0, 1.5]), Source(tr)
    m_static, m_moving = Microphone([1.0, 1.0, 1.5]), Microphone(tr)
    assert (s_static == s_moving) is False
    assert (s_moving == s_static) is False
    assert (s_static != s_moving) is True
    assert (m_static == m_moving) is False
    assert (m_moving == m_static) is False
    assert (m_static != m_moving) is True

    # 3. Trajectory does not flip caller-owned numpy arrays to read-only
    t_in = np.array([0.0, 1.0], dtype=np.float64)
    p_in = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    tr_copy = Trajectory(t_in, p_in)
    assert t_in.flags.writeable and p_in.flags.writeable
    t_in[1] = 99.0
    p_in[1, 0] = 99.0
    assert tr_copy.t_end == 1.0
    np.testing.assert_allclose(tr_copy.position_at(1.0), [1.0, 0.0, 0.0])

    # 4. with_offset validates n_samples even when orientations is None
    with pytest.raises(ValueError, match="n_samples"):
        tr_copy.with_offset([0.1, 0.0, 0.0], n_samples=-3)
    tr_resampled = tr_copy.with_offset([0.1, 0.0, 0.0], n_samples=5)
    assert tr_resampled.n_keyframes == 5

    # 5. Out-of-room ShoeBox mic short-circuits to 0 paths; empty signal + delay returns zeros
    dyn_oob = sim.compute_dynamic(
        Source(src_p), Microphone([50.0, 50.0, 50.0]), duration=0.1
    )
    assert dyn_oob._ism_pairs[0][0].delays_samples.shape[0] == 0
    assert dyn_oob._ism_pairs[0][0].max_delay_samples == 0.0
    y_empty = dyn.convolve(np.array([], dtype=np.float64), delays=0.02)
    assert y_empty.shape == (1, 1, 0)

    # 6. C++ vdl_render buffer & bounds checks + hop_samples < 1.0 determinism
    sig = np.ones((1, 64), dtype=np.float64)
    s_idx = np.zeros(1, dtype=np.int32)
    dels = np.full((1, 4), 2.5, dtype=np.float64)
    gns = np.ones((1, 4), dtype=np.float64)

    # Reject non-ndarray, read-only, float32, and non-contiguous output buffers
    with pytest.raises(RuntimeError, match="numpy array"):
        pra.libroom.vdl_render(
            sig, s_idx, dels, gns, 16.0, memoryview(bytearray(64 * 8)), 16, 1024, 1
        )
    ro_out = np.zeros(64, dtype=np.float64)
    ro_out.setflags(write=False)
    with pytest.raises(RuntimeError, match="writeable"):
        pra.libroom.vdl_render(sig, s_idx, dels, gns, 16.0, ro_out, 16, 1024, 1)
    with pytest.raises(RuntimeError, match="float64"):
        pra.libroom.vdl_render(
            sig, s_idx, dels, gns, 16.0, np.zeros(64, dtype=np.float32), 16, 1024, 1
        )
    with pytest.raises(RuntimeError, match="C-contiguous"):
        pra.libroom.vdl_render(
            sig,
            s_idx,
            dels,
            gns,
            16.0,
            np.zeros(128, dtype=np.float64)[::2],
            16,
            1024,
            1,
        )
    with pytest.raises(RuntimeError, match="hop_samples"):
        pra.libroom.vdl_render(
            sig, s_idx, dels, gns, 1e-320, np.zeros(64, dtype=np.float64), 16, 1024, 1
        )
    with pytest.raises(RuntimeError, match="lut_phases"):
        pra.libroom.vdl_render(
            sig, s_idx, dels, gns, 16.0, np.zeros(64, dtype=np.float64), 16, 1 << 25, 1
        )

    # hop_samples < 1.0 determinism across num_threads
    dels_sub = np.full((1, 200), 4.25, dtype=np.float64)
    gns_sub = np.ones((1, 200), dtype=np.float64)
    out_s1 = np.zeros(64, dtype=np.float64)
    out_s4 = np.zeros(64, dtype=np.float64)
    pra.libroom.vdl_render(sig, s_idx, dels_sub, gns_sub, 0.35, out_s1, 16, 1024, 1)
    pra.libroom.vdl_render(sig, s_idx, dels_sub, gns_sub, 0.35, out_s4, 16, 1024, 4)
    np.testing.assert_array_equal(out_s1, out_s4)
    assert np.min(out_s1[15:50]) > 0.999


def test_physics_audit_regressions():
    """Verify deep physics audit fixes: occlusion 1/d fade-out guard, Newton-Raphson
    retarded-time accuracy at 100 m/s + supersonic rejection, exact hop alignment for
    short non-integer duration, truncated-duration keyframe check, and moving-both discovery.
    """
    # 1. Doorway/L-corner occlusion fade-out must NOT suffer 1/d explosion when an
    #    invalid mirror image passes right on top of the microphone.
    corners = np.array(
        [[0.0, 0.0], [6.0, 0.0], [6.0, 3.0], [3.0, 3.0], [3.0, 6.0], [0.0, 6.0]]
    )
    geo_l = RoomGeometry.from_floorplan(
        corners, height=3.0, materials=pra.Material(0.2)
    )
    # Mic at [2.96, 2.86, 1.5]; source walks from [2.84, 3.22, 1.5] to [3.08, 2.74, 1.5]
    # crossing the x=3.0 wall plane so its invalid mirror image across x=3.0 lands on
    # [2.96, 2.86, 1.5] == mic (dist -> 0) during raised-cosine fade-out!
    tr_corner = Trajectory.linear([2.84, 3.22, 1.5], [3.08, 2.74, 1.5], duration=0.2)
    sim_l = Simulator(
        geo_l,
        fs=16000,
        ism=ISMConfig(max_order=1),
        rt=None,
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=200.0, visibility_fade_time=0.05),
    )
    dyn_l = sim_l.compute_dynamic(Source(tr_corner), Microphone([2.96, 2.86, 1.5]))
    pair_l = dyn_l._ism_pairs[0][0]
    # Without the d_min_vis floor, gain spiked > 1e4; with the fix, all gains stay bounded (< 20).
    assert float(np.max(np.abs(pair_l.gains))) < 20.0
    sig_l = np.sin(2.0 * np.pi * 500.0 * np.arange(int(0.2 * 16000)) / 16000)
    y_l = dyn_l.render(sig_l)[0]
    assert np.all(np.isfinite(y_l)) and float(np.max(np.abs(y_l))) < 20.0

    # 2. Newton-Raphson retarded-time accuracy at 100 m/s (M = 0.29) + supersonic rejection
    fs_d = 48000
    c = 343.0
    v_fast = 100.0
    dur_fast = 0.4
    # Source starts at x=0 moving toward mic at x=100 m
    tr_fast = Trajectory.linear(
        [0.0, 0.0, 0.0], [v_fast * dur_fast, 0.0, 0.0], duration=dur_fast
    )
    sim_an = Simulator(
        AnechoicGeometry(),
        fs=fs_d,
        medium=Medium(c=c),
        rir=RIRConfig(hpf_enable=False),
    )
    dyn_fast = sim_an.compute_dynamic(Source(tr_fast), Microphone([100.0, 0.0, 0.0]))
    # Check exact analytical retarded time at t = 0.35 s (strictly interior to [0, 0.4]):
    # t_e = (t - 100/c) / (1 - v/c), delay = (t - t_e) * fs
    t_arr = dyn_fast.control_times
    idx_check = int(np.argmin(np.abs(t_arr - 0.35)))
    t_val = float(t_arr[idx_check])
    t_e_exact = (t_val - 100.0 / c) / (1.0 - v_fast / c)
    delay_exact_samp = (t_val - t_e_exact) * fs_d
    delay_got_samp = float(dyn_fast._ism_pairs[0][0].delays_samples[0, idx_check])
    assert abs(delay_got_samp - delay_exact_samp) < 1e-8

    # Supersonic source (>= c) must raise ValueError
    tr_super = Trajectory.linear([0.0, 0.0, 0.0], [350.0, 0.0, 0.0], duration=1.0)
    with pytest.raises(ValueError, match="supersonic"):
        sim_an.compute_dynamic(Source(tr_super), Microphone([500.0, 0.0, 0.0]))

    # 3. Short non-integer duration < 1/update_rate keeps exact moving-receiver Doppler
    dur_short = 0.04  # 0.04 * 10 Hz = 0.4 < 1.0!
    v_rx = 25.0
    tr_rx_short = Trajectory.linear(
        [10.0, 0.0, 0.0], [10.0 - v_rx * dur_short, 0.0, 0.0], duration=dur_short
    )
    sim_short = Simulator(
        AnechoicGeometry(),
        fs=fs_d,
        medium=Medium(c=c),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=10.0),
    )
    dyn_short = sim_short.compute_dynamic(
        Source([0.0, 0.0, 0.0]), Microphone(tr_rx_short)
    )
    # Control frame 1 must land on exact duration (no velocity stretching!)
    assert abs(float(dyn_short.control_times[-1]) - dur_short) < 1e-12
    # Delay slope d(tau)/dt must match -v_rx / c exactly
    d_s = dyn_short._ism_pairs[0][0].delays_samples[0]
    slope = (d_s[-1] - d_s[0]) / (dur_short * fs_d)
    assert abs(slope - (-v_rx / c)) < 1e-6

    # 4. Source trajectory leaving room AFTER explicit shorter `duration` succeeds
    geo_sb = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.2))
    sim_sb = Simulator(geo_sb, fs=16000, ism=ISMConfig(max_order=1), rt=None)
    tr_later_oob = Trajectory(
        times=[0.0, 0.2, 0.5],
        positions=[[1.0, 2.0, 1.5], [3.0, 2.0, 1.5], [20.0, 2.0, 1.5]],
        interpolation="linear",
    )
    dyn_trunc = sim_sb.compute_dynamic(
        Source(tr_later_oob), Microphone([4.0, 2.0, 1.5]), duration=0.15
    )
    assert dyn_trunc.duration == 0.15

    # 5. Moving source + moving mic in non-convex L-shaped room discovers reflections cleanly
    tr_m_l = Trajectory.linear([4.5, 1.5, 1.5], [1.5, 4.5, 1.5], duration=0.2)
    tr_s_l = Trajectory.linear([1.2, 1.2, 1.5], [4.5, 1.8, 1.5], duration=0.2)
    dyn_both_l = sim_l.compute_dynamic(Source(tr_s_l), Microphone(tr_m_l))
    assert dyn_both_l._ism_pairs[0][0].delays_samples.shape[0] > 1
    y_both_l = dyn_both_l.render(sig_l)
    assert np.all(np.isfinite(y_both_l)) and np.max(np.abs(y_both_l)) > 0.05
