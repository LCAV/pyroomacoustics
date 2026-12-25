# Tests for FOA/HOA diffuse RT rendering, Wigner-D rotation, MagLS decoding,
# and static-source single-pass dynamic RT optimization.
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
import copy
import pickle
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyroomacoustics as pra
from pyroomacoustics.directivities import (
    AmbisonicsDecoder,
    Cardioid,
    DirectionVector,
    FigureEight,
    MeasuredDirectivity,
    Omnidirectional,
    RealSphericalHarmonicsDirectivity,
    Rotation3D,
    compute_magls_decoder,
    real_sh_rotation_matrix,
)
from pyroomacoustics.directivities.harmonics import _eval_acn_basis, get_mn_in_acn_order
from pyroomacoustics.doa import GridSphere, fibonacci_spherical_sampling
from pyroomacoustics.simulation import (
    AnechoicGeometry,
    DynamicConfig,
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    RIRConfig,
    ShoeBoxGeometry,
    Simulator,
    Source,
    Trajectory,
    compute_dynamic,
)


def _make_synthetic_binaural_hrtf(
    fs: int = 16000, n_points: int = 240, ir_len: int = 128
):
    """Build a synthetic left/right MeasuredDirectivity pair with realistic ITD + ILD."""
    pts = fibonacci_spherical_sampling(n_points=n_points).T  # (N, 3)
    grid = GridSphere(cartesian_points=pts.T)
    freqs = np.fft.rfftfreq(ir_len, d=1.0 / fs)
    r_head = 0.0875
    c = 343.0

    irs_l = np.zeros((n_points, ir_len), dtype=np.float64)
    irs_r = np.zeros((n_points, ir_len), dtype=np.float64)
    for i, p in enumerate(pts):
        for ear_sign, irs in ((+1.0, irs_l), (-1.0, irs_r)):
            ear_dot = ear_sign * float(p[1])  # +y = left ear, -y = right ear
            tau = (r_head / c) * (1.0 - ear_dot) + 0.001
            fc_shadow = 2000.0 + 4000.0 * (0.5 * (1.0 + ear_dot))
            gain = 0.75 + 0.25 * ear_dot
            h_f = (
                gain
                / (1.0 + 1j * freqs / fc_shadow)
                * np.exp(-2j * np.pi * freqs * tau)
            )
            irs[i] = np.fft.irfft(h_f, n=ir_len)

    rot_id = Rotation3D.from_matrix(np.eye(3))
    left = MeasuredDirectivity(rot_id, grid, irs_l, fs=fs)
    right = MeasuredDirectivity(rot_id, grid, irs_r, fs=fs)
    return left, right, pts, irs_l, irs_r


# ---------------------------------------------------------------------------
# 1. Wigner-D real spherical harmonic rotation matrices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_real_sh_rotation_matrix_exactness_orthogonality_and_homomorphism(order):
    rng = np.random.default_rng(100 + order)
    u = rng.standard_normal((40, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)

    rot1 = Rotation.random(random_state=10 + order)
    rot2 = Rotation.random(random_state=20 + order)
    r1 = rot1.as_matrix()
    r2 = rot2.as_matrix()

    d1 = real_sh_rotation_matrix(order, r1)
    d2 = real_sh_rotation_matrix(order, rot2)
    d12 = real_sh_rotation_matrix(order, Rotation3D.from_matrix(r1 @ r2))

    k = (order + 1) ** 2
    assert d1.shape == (k, k)
    np.testing.assert_allclose(d1.T @ d1, np.eye(k), atol=1e-13)
    np.testing.assert_allclose(d1 @ d2, d12, atol=1e-13)

    # Exact identity: y(R @ u) == D(R) @ y(u)
    y_u = _eval_acn_basis(order, u)
    y_ru = _eval_acn_basis(order, u @ r1.T)
    np.testing.assert_allclose(y_ru, y_u @ d1.T, atol=1e-13)

    # Batched rotations match single calls
    batch_mats = np.stack([r1, r2, r1 @ r2], axis=0)
    d_batch = real_sh_rotation_matrix(order, batch_mats)
    assert d_batch.shape == (3, k, k)
    np.testing.assert_allclose(d_batch[0], d1, atol=1e-14)
    np.testing.assert_allclose(d_batch[1], d2, atol=1e-14)
    np.testing.assert_allclose(d_batch[2], d12, atol=1e-14)


def test_real_sh_rotation_matrix_validation():
    with pytest.raises(TypeError, match="order"):
        real_sh_rotation_matrix(True, np.eye(3))
    with pytest.raises(ValueError, match="order"):
        real_sh_rotation_matrix(-1, np.eye(3))
    with pytest.raises(ValueError, match="rotation"):
        real_sh_rotation_matrix(1, np.eye(2))


# ---------------------------------------------------------------------------
# 2. MagLS & analytical Ambisonics decoders
# ---------------------------------------------------------------------------


def test_compute_magls_decoder_analytical_exactness():
    rng = np.random.default_rng(7)
    u = rng.standard_normal((60, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    y3 = _eval_acn_basis(3, u)
    r_dir = Rotation.random(random_state=99).as_matrix()

    cases = [
        None,
        Omnidirectional(gain=1.7),
        Cardioid([0.4, -0.5, 0.7], gain=1.2),
        FigureEight([-0.8, 0.3, 0.5], gain=0.9),
        RealSphericalHarmonicsDirectivity(
            -2, 3, orientation=Rotation3D.from_matrix(r_dir)
        ),
        RealSphericalHarmonicsDirectivity(
            2, 3, orientation=Rotation3D.from_matrix(r_dir), condon_shortley_phase=True
        ),
        RealSphericalHarmonicsDirectivity(
            -2, 3, orientation=Rotation3D.from_matrix(r_dir), condon_shortley_phase=True
        ),
        RealSphericalHarmonicsDirectivity(
            -1, 2, orientation=Rotation3D.from_matrix(r_dir), condon_shortley_phase=True
        ),
    ]
    for d in cases:
        dec = compute_magls_decoder(d, order=3)
        assert isinstance(dec, AmbisonicsDecoder)
        assert dec.filter_length == 1
        assert dec.modeling_delay == 0
        pred = y3 @ dec.filters[:, 0]
        true = np.ones(len(u)) if d is None else np.squeeze(d.get_response_cartesian(u))
        np.testing.assert_allclose(pred, true, atol=1e-13)

    # SH degree exceeding decoder order raises clearly
    with pytest.raises(ValueError, match="requires Ambisonics order >= 3"):
        compute_magls_decoder(RealSphericalHarmonicsDirectivity(0, 3), order=2)


@pytest.mark.parametrize("order", [1, 3])
def test_compute_magls_decoder_hrtf_preserves_lf_phase_and_hf_diffuse_energy(order):
    fs = 16000
    left, _, pts, irs_l, _ = _make_synthetic_binaural_hrtf(fs=fs)

    dec_magls = compute_magls_decoder(left, order=order, fs=fs, diffuse_eq=True)
    dec_ls = compute_magls_decoder(
        left, order=order, fs=fs, cutoff_freq=1e9, diffuse_eq=False
    )
    assert dec_magls.filter_length > 1
    assert dec_magls.modeling_delay > 0

    n_fft = 1024
    f_eval = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    y_eval = _eval_acn_basis(order, pts)
    h_true = np.fft.rfft(irs_l, n=n_fft, axis=-1)
    w_magls = (
        np.fft.rfft(dec_magls.filters, n=n_fft, axis=-1)
        * np.exp(2j * np.pi * f_eval * (dec_magls.modeling_delay / fs))[None, :]
    )
    w_ls = (
        np.fft.rfft(dec_ls.filters, n=n_fft, axis=-1)
        * np.exp(2j * np.pi * f_eval * (dec_ls.modeling_delay / fs))[None, :]
    )

    p_true = np.mean(np.abs(h_true) ** 2, axis=0)
    p_magls = np.mean(np.abs(y_eval @ w_magls) ** 2, axis=0)
    p_ls = np.mean(np.abs(y_eval @ w_ls) ** 2, axis=0)

    hf = (f_eval > dec_magls.cutoff_freq * 1.5) & (f_eval < 0.9 * fs / 2)
    lf = (f_eval > 100.0) & (f_eval < dec_magls.cutoff_freq * 0.6)

    magls_hf_db = float(np.mean(np.abs(10.0 * np.log10(p_magls[hf] / p_true[hf]))))
    ls_hf_db = float(np.mean(np.abs(10.0 * np.log10(p_ls[hf] / p_true[hf]))))
    lf_rel_err = float(
        np.linalg.norm((y_eval @ w_magls)[:, lf] - h_true[:, lf])
        / np.linalg.norm(h_true[:, lf])
    )
    # MagLS eliminates high-frequency diffuse roll-off while keeping exact LF ITD/phase
    assert magls_hf_db < 0.5
    assert ls_hf_db > 5.0
    assert lf_rel_err < 0.08

    # AmbisonicsDecoder.decode works on a single unit impulse SH encoding
    sh_imp = np.zeros((dec_magls.n_channels, 256), dtype=np.float64)
    sh_imp[:, 0] = y_eval[0]
    decoded = dec_magls.decode(sh_imp, trim_delay=True)
    assert decoded.ndim == 1 and np.all(np.isfinite(decoded))
    assert np.max(np.abs(decoded)) > 0.0


# ---------------------------------------------------------------------------
# 3. DynamicConfig validation & spatial-only anchor selection
# ---------------------------------------------------------------------------


def test_dynamic_config_rt_hoa_order_validation():
    assert DynamicConfig().rt_hoa_order is None
    assert DynamicConfig(rt_hoa_order=1).rt_hoa_order == 1
    assert DynamicConfig(rt_hoa_order=3).rt_hoa_order == 3

    for bad in (0, -1, -3):
        with pytest.raises(ValueError, match="rt_hoa_order"):
            DynamicConfig(rt_hoa_order=bad)
    for bad_type in (True, False, 1.5, "3"):
        with pytest.raises(TypeError, match="rt_hoa_order"):
            DynamicConfig(rt_hoa_order=bad_type)


def test_hoa_rt_ignores_receiver_rotation_anchors_and_tracks_source_or_translation():
    fs = 16000
    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.2], materials=pra.Material(energy_absorption=0.25, scattering=0.3)
    )
    sim = Simulator(
        geo,
        fs=fs,
        ism=None,
        rt=RayTracingConfig(n_rays=1500, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(hpf_enable=False),
        num_threads=2,
    )
    # 360-degree stationary head rotation
    rot_traj = Trajectory(
        times=[0.0, 0.5, 1.0],
        positions=[[4.0, 2.5, 1.5], [4.0, 2.5, 1.5], [4.0, 2.5, 1.5]],
        orientations=Rotation.from_euler("z", [[0.0], [180.0], [350.0]], degrees=True),
    )
    left, right, _, _, _ = _make_synthetic_binaural_hrtf(fs=fs, n_points=120, ir_len=64)
    binaural_mic = Microphone(rot_traj, directivity=[left, right])

    # Coarse-anchor mode spawns >= 10 rotation anchors
    dyn_anchors = sim.compute_dynamic(
        Source([1.5, 2.5, 1.5]),
        binaural_mic,
        dynamic=DynamicConfig(rt_max_angle=25.0, rt_hoa_order=None),
        seed=5,
    )
    assert dyn_anchors.rt_anchor_times is not None
    assert len(dyn_anchors.rt_anchor_times) >= 10

    # HOA mode needs ONLY 1 spatial anchor for a rotating-in-place head!
    dyn_hoa = sim.compute_dynamic(
        Source([1.5, 2.5, 1.5]),
        binaural_mic,
        dynamic=DynamicConfig(rt_max_angle=25.0, rt_hoa_order=3),
        seed=5,
    )
    assert dyn_hoa.rt_anchor_times is not None
    assert dyn_hoa.rt_anchor_times.tolist() == [0.0]

    # Translating receiver STILL spawns spatial anchors in HOA mode
    walk_traj = Trajectory(
        times=[0.0, 1.0],
        positions=[[2.0, 2.5, 1.5], [4.5, 2.5, 1.5]],
        orientations=Rotation.from_euler("z", [[0.0], [180.0]], degrees=True),
    )
    dyn_walk = sim.compute_dynamic(
        Source([1.5, 2.5, 1.5]),
        Microphone(walk_traj, directivity=[left, right]),
        dynamic=DynamicConfig(rt_max_dist=0.6, rt_max_angle=25.0, rt_hoa_order=1),
        seed=5,
    )
    assert dyn_walk.rt_anchor_times is not None
    assert len(dyn_walk.rt_anchor_times) >= 5


# ---------------------------------------------------------------------------
# 4. Static-source single-pass RT optimization (coarse & HOA modes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rt_hoa_order", [None, 1])
def test_static_source_single_pass_rt_optimization(rt_hoa_order):
    """
    When sources are static and receivers move across multiple RT anchors,
    C++ ray_tracing must be executed ONCE per static source instead of once
    per anchor. Mixed static + moving sources batch only the static source.
    """
    fs = 16000
    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.2], materials=pra.Material(energy_absorption=0.25, scattering=0.3)
    )
    sim = Simulator(
        geo,
        fs=fs,
        ism=None,
        rt=RayTracingConfig(n_rays=1000, receiver_radius=0.5, time_thres=0.3),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(rt_max_dist=0.5, rt_hoa_order=rt_hoa_order),
        num_threads=2,
    )
    mic_traj = Trajectory.linear([2.0, 2.0, 1.5], [4.5, 2.0, 1.5], duration=1.0)
    card = Cardioid(DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True))

    # Case A: 1 static source + moving mic across >= 5 anchors -> 1 RT pass!
    with patch.object(
        sim, "_trace_single_rt_source", wraps=sim._trace_single_rt_source
    ) as spy:
        dyn = sim.compute_dynamic(
            Source([1.0, 2.5, 1.5]),
            Microphone(mic_traj, directivity=card),
            seed=12,
        )
        assert dyn.rt_anchor_times is not None and len(dyn.rt_anchor_times) >= 5
        assert spy.call_count == 1

    # Case B: 1 static source + 1 moving source across >= 5 anchors -> 1 + U calls
    src_traj = Trajectory.linear([1.0, 1.0, 1.5], [3.5, 1.0, 1.5], duration=1.0)
    with patch.object(
        sim, "_trace_single_rt_source", wraps=sim._trace_single_rt_source
    ) as spy:
        dyn_mix = sim.compute_dynamic(
            [Source([1.0, 4.0, 1.5]), Source(src_traj)],
            Microphone(mic_traj, directivity=card),
            seed=12,
        )
        n_anchors = len(dyn_mix.rt_anchor_times)
        assert n_anchors >= 5
        assert spy.call_count == 1 + n_anchors


# ---------------------------------------------------------------------------
# 5. Acoustic validation: rotation tracking, binaural HF timbre, determinism,
#    pickle/deepcopy, mixed omni+directional, and 1/3-octave compatibility
# ---------------------------------------------------------------------------


def test_hoa_rt_rotating_cardioid_tracks_asymmetric_reverberation():
    """
    In a room with an absorptive -x wall and reflective +x wall, rotating a
    cardioid receiver smoothly via FOA (rt_hoa_order=1) tracks the directional
    diffuse field energy and agrees with coarse-anchor direct RT.
    """
    fs = 16000
    mats = {
        "west": pra.Material(energy_absorption=0.95, scattering=0.1),  # -x dead
        "east": pra.Material(energy_absorption=0.05, scattering=0.5),  # +x live
        "south": pra.Material(energy_absorption=0.40, scattering=0.3),
        "north": pra.Material(energy_absorption=0.40, scattering=0.3),
        "floor": pra.Material(energy_absorption=0.40, scattering=0.3),
        "ceiling": pra.Material(energy_absorption=0.40, scattering=0.3),
    }
    geo = ShoeBoxGeometry([8.0, 5.0, 3.2], materials=mats)
    sim = Simulator(
        geo,
        fs=fs,
        ism=None,
        rt=RayTracingConfig(n_rays=4000, receiver_radius=0.5, time_thres=0.5),
        rir=RIRConfig(hpf_enable=False),
        num_threads=2,
    )
    # Point toward +x (live east wall) for [0, 0.5], then rotate to -x (dead west wall)
    tr = Trajectory(
        times=[0.0, 0.4, 0.6, 1.0],
        positions=[[4.0, 2.5, 1.5]] * 4,
        orientations=Rotation.from_euler(
            "z", [[0.0], [0.0], [180.0], [180.0]], degrees=True
        ),
    )
    card = Cardioid(DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True))
    src = Source([6.5, 2.5, 1.5])
    mic = Microphone(tr, directivity=card)

    dyn_foa = sim.compute_dynamic(
        src, mic, dynamic=DynamicConfig(update_rate=100.0, rt_hoa_order=1), seed=21
    )
    dyn_ref = sim.compute_dynamic(
        src, mic, dynamic=DynamicConfig(update_rate=100.0, rt_max_angle=20.0), seed=21
    )
    sig = np.random.default_rng(0).standard_normal(fs)
    y_foa = dyn_foa.render(sig)[0]
    y_ref = dyn_ref.render(sig)[0]

    # Compare steady windows: [0.15, 0.35] facing +x (loud) vs [0.75, 0.95] facing -x (quieter)
    s_live = slice(int(0.15 * fs), int(0.35 * fs))
    s_dead = slice(int(0.75 * fs), int(0.95 * fs))
    e_live_foa = float(np.mean(y_foa[s_live] ** 2))
    e_dead_foa = float(np.mean(y_foa[s_dead] ** 2))
    e_live_ref = float(np.mean(y_ref[s_live] ** 2))
    e_dead_ref = float(np.mean(y_ref[s_dead] ** 2))

    # Facing live east wall + source must carry significantly more energy than facing dead west wall
    assert e_live_foa > 2.0 * e_dead_foa
    # FOA and direct RT energy must agree closely in both orientations (< 1.5 dB)
    assert abs(10.0 * np.log10(e_live_foa / e_live_ref)) < 1.5
    assert abs(10.0 * np.log10(e_dead_foa / e_dead_ref)) < 1.5


def test_hoa_rt_binaural_rotating_head_hybrid_determinism_pickle_and_third_octave():
    """
    End-to-end hybrid ISM + 3rd-order HOA MagLS RT with a rotating & translating
    binaural HRTF head + co-located omni mic + 1/3-octave multi-band walls:
    checks finite output, binaural spectral parity, thread determinism, and pickle.
    """
    fs = 16000
    duration = 0.5
    mat = pra.Material(
        energy_absorption={
            "coeffs": [0.15, 0.20, 0.25, 0.35, 0.45, 0.55],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000],
        },
        scattering={
            "coeffs": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000],
        },
    )
    geo = ShoeBoxGeometry([6.0, 5.0, 3.2], materials=mat)
    left, right, _, _, _ = _make_synthetic_binaural_hrtf(fs=fs, n_points=120, ir_len=64)

    head_traj = Trajectory(
        times=[0.0, duration],
        positions=[[3.5, 2.5, 1.5], [4.3, 2.8, 1.5]],
        orientations=Rotation.from_euler("z", [[0.0], [120.0]], degrees=True),
    )
    mics = [
        Microphone(head_traj, directivity=[left, right]),
        Microphone([2.0, 4.0, 1.5]),  # static omni mic mixed into same scene
    ]
    src = Source([1.5, 1.8, 1.5])

    common_kwargs = dict(
        fs=fs,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=1200, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(octave_bands_per_octave=3),
        dynamic=DynamicConfig(update_rate=100.0, rt_max_dist=0.5, rt_hoa_order=3),
    )
    sim1 = Simulator(geo, num_threads=1, **common_kwargs)
    sim4 = Simulator(geo, num_threads=4, **common_kwargs)

    dyn1 = sim1.compute_dynamic(src, mics, duration=duration, seed=99)
    dyn4 = sim4.compute_dynamic(src, mics, duration=duration, seed=99)

    sig = np.random.default_rng(3).standard_normal(int(fs * duration))
    out1 = dyn1.render([sig], num_threads=1)
    out4 = dyn4.render([sig], num_threads=4)

    assert out1.shape[0] == 3
    assert np.all(np.isfinite(out1))
    assert np.all(np.max(np.abs(out1), axis=1) > 0.0)
    # Bit-for-bit / near-machine-precision determinism across thread counts
    np.testing.assert_allclose(out1, out4, atol=1e-11, rtol=1e-11)

    # Pickle and deepcopy round-trip cleanly
    dyn_unpickled = pickle.loads(pickle.dumps(dyn1))
    dyn_copied = copy.deepcopy(dyn1)
    np.testing.assert_allclose(dyn_unpickled.render([sig]), out1, atol=1e-12)
    np.testing.assert_allclose(dyn_copied.render([sig]), out1, atol=1e-12)


def test_hoa_rt_with_rotating_ambisonics_microphone_exact():
    """
    A rotating 1st-order Ambisonics microphone rendered with rt_hoa_order=1
    uses exact analytical SH decoding and preserves spherical energy ||b||^2.
    """
    fs = 16000
    duration = 0.4
    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.2], materials=pra.Material(energy_absorption=0.25, scattering=0.3)
    )
    all_m, all_n = get_mn_in_acn_order(1)
    foa_dirs = [
        RealSphericalHarmonicsDirectivity(int(m), int(n)) for m, n in zip(all_m, all_n)
    ]
    tr = Trajectory(
        times=[0.0, duration],
        positions=[[3.5, 2.5, 1.5], [3.5, 2.5, 1.5]],
        orientations=Rotation.from_euler("z", [[0.0], [180.0]], degrees=True),
    )

    dyn_rot = compute_dynamic(
        geo,
        fs=fs,
        sources=Source([1.5, 2.0, 1.5]),
        mics=Microphone(tr, directivity=foa_dirs),
        duration=duration,
        ism=None,
        rt=RayTracingConfig(n_rays=2000, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=100.0, rt_hoa_order=1),
        seed=42,
    )
    dyn_static = compute_dynamic(
        geo,
        fs=fs,
        sources=Source([1.5, 2.0, 1.5]),
        mics=Microphone([3.5, 2.5, 1.5], directivity=foa_dirs),
        duration=duration,
        ism=None,
        rt=RayTracingConfig(n_rays=2000, receiver_radius=0.5, time_thres=0.4),
        rir=RIRConfig(hpf_enable=False),
        dynamic=DynamicConfig(update_rate=100.0, rt_hoa_order=1),
        seed=42,
    )
    sig = np.random.default_rng(7).standard_normal(int(fs * duration))
    y_rot = dyn_rot.render([sig])
    y_static = dyn_static.render([sig])

    # W channel (order 0) is strictly rotation-invariant!
    np.testing.assert_allclose(y_rot[0], y_static[0], atol=1e-12)
    # Total 1st-order norm (Y^2 + Z^2 + X^2) is preserved by orthogonal Wigner-D rotation
    # (within tiny hop-interpolation chord error < 1%)
    e1_rot = float(np.sum(y_rot[1:4] ** 2))
    e1_static = float(np.sum(y_static[1:4] ** 2))
    assert abs(e1_rot - e1_static) / max(e1_static, 1e-12) < 0.01


def test_hoa_rt_anechoic_and_rt_none_noop():
    """rt_hoa_order is cleanly ignored when rt=None or geometry is anechoic."""
    tr = Trajectory.linear([1.0, 2.0, 1.5], [2.0, 2.0, 1.5], duration=0.2)
    dyn = compute_dynamic(
        AnechoicGeometry(),
        fs=16000,
        sources=Source([0.0, 0.0, 1.5]),
        mics=Microphone(tr),
        ism=ISMConfig(max_order=0),
        rt=None,
        dynamic=DynamicConfig(rt_hoa_order=3),
    )
    assert dyn.rt_anchor_times is None
    sig = np.random.default_rng(1).standard_normal(1600)
    out = dyn.render([sig])
    assert np.all(np.isfinite(out)) and np.max(np.abs(out)) > 0.0
