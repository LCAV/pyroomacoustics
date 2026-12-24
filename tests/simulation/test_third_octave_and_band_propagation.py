# Tests for 1/3-octave filterbank configuration and Simulator -> Directivity band propagation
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
import concurrent.futures

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pyroomacoustics as pra
from pyroomacoustics.directivities import Directivity, MeasuredDirectivity, Rotation3D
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
    compute_rir,
)


def _make_synthetic_measured_directivity(
    fs: int = 16000, n_points: int = 64, ir_len: int = 64
) -> MeasuredDirectivity:
    """Create a synthetic frequency-dependent MeasuredDirectivity without SOFA files."""
    pts = fibonacci_spherical_sampling(n_points=n_points)  # (3, N)
    grid = GridSphere(cartesian_points=pts)
    irs = np.zeros((n_points, ir_len), dtype=np.float64)
    # Give front (+x) a crisp broadband impulse and back (-x) a low-pass impulse
    # so per-band energy genuinely varies with direction and frequency.
    n = np.arange(ir_len, dtype=np.float64)
    for i in range(n_points):
        frontness = 0.5 * (1.0 + float(pts[0, i]))  # in [0, 1]
        # Blend between sharp impulse (front) and 1-pole low-pass (back)
        pole = 0.85 * (1.0 - 0.8 * frontness)
        h = (1.0 - pole) * (pole**n)
        # Scale amplitude smoothly with frontness
        irs[i] = (0.3 + 0.7 * frontness) * h
    return MeasuredDirectivity(
        orientation=Rotation3D.from_matrix(np.eye(3)),
        grid=grid,
        impulse_responses=irs,
        fs=fs,
    )


def _multiband_wall_material() -> pra.Material:
    return pra.Material(
        energy_absorption={
            "coeffs": [0.10, 0.15, 0.25, 0.35, 0.45, 0.55],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000],
        },
        scattering={
            "coeffs": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000],
        },
    )


class _LegacySignatureDirectivity(Directivity):
    """Custom Directivity whose sample_rays does NOT accept `octave_bands`."""

    @property
    def is_impulse_response(self):
        return False

    @property
    def filter_len_ir(self):
        return 1

    def get_response(self, azimuth, colatitude=None, magnitude=False, degrees=True):
        return np.ones(np.shape(azimuth), dtype=np.float64)

    def get_response_cartesian(self, directions, magnitude=False):
        return np.ones(directions.shape[0], dtype=np.float64)

    def sample_rays(self, n_rays, rng=None):
        rays = fibonacci_spherical_sampling(n_points=n_rays).T
        energies = np.ones((n_rays, 1), dtype=np.float64)
        return rays, energies


def test_rir_config_octave_bands_validation_and_hash():
    cfg1 = RIRConfig()
    assert cfg1.octave_bands_per_octave == 1
    assert cfg1.octave_bands_n_fft is None
    assert cfg1.resolve_octave_bands_n_fft(16000) == 512
    assert cfg1.resolve_octave_bands_n_fft(48000) == 512

    cfg3 = RIRConfig(octave_bands_per_octave=3)
    assert cfg3.octave_bands_per_octave == 3
    assert cfg3.resolve_octave_bands_n_fft(16000) == 1024
    assert cfg3.resolve_octave_bands_n_fft(44100) == 4096
    assert cfg3.resolve_octave_bands_n_fft(48000) == 4096

    # Hashable and distinct
    assert hash(cfg1) != hash(cfg3)
    assert {cfg1: "oct", cfg3: "third"}[RIRConfig(octave_bands_per_octave=3)] == "third"

    # Invalid octave_bands_per_octave
    for bad in (0, 2, 4, 6, -1):
        with pytest.raises(ValueError, match="octave_bands_per_octave"):
            RIRConfig(octave_bands_per_octave=bad)
    for bad_type in (True, False, 3.0, "3"):
        with pytest.raises(TypeError, match="octave_bands_per_octave"):
            RIRConfig(octave_bands_per_octave=bad_type)

    # Invalid octave_bands_n_fft
    with pytest.raises(ValueError, match="octave_bands_n_fft"):
        RIRConfig(octave_bands_n_fft=1)
    with pytest.raises(TypeError, match="octave_bands_n_fft"):
        RIRConfig(octave_bands_n_fft=True)


@pytest.mark.parametrize(
    "fs,expected_bands",
    [(16000, 19), (44100, 22), (48000, 22)],
)
def test_build_octave_bands_third_octave_auto_sizing(fs, expected_bands):
    cfg = RIRConfig(octave_bands_per_octave=3)
    fb = cfg.build_octave_bands(fs)
    assert fb.third is True
    assert fb.n_bands == expected_bands
    assert np.all(fb.get_bw() > 0.0)
    assert np.all(np.sum(fb.filters**2, axis=0) > 0.0)


def test_build_octave_bands_rejects_too_small_explicit_n_fft():
    # At 48 kHz, 125 Hz 1/3-octave band collapses to 0 bins with n_fft=512
    cfg = RIRConfig(octave_bands_per_octave=3, octave_bands_n_fft=512)
    with pytest.raises(ValueError, match="octave_bands_n_fft=512 is too small"):
        cfg.build_octave_bands(48000)

    # Very low base_freq with auto n_fft=None scales up smoothly even for 1-octave
    cfg_low = RIRConfig(octave_bands_base_freq=31.25, octave_bands_per_octave=1)
    fb_low = cfg_low.build_octave_bands(48000)
    assert fb_low.n_fft >= 1024
    assert np.all(fb_low.get_bw() > 0.0)

    # Sampling rate too low for base_freq
    with pytest.raises(ValueError, match="too low for octave_bands_base_freq"):
        RIRConfig(octave_bands_base_freq=500.0).build_octave_bands(800)


@pytest.mark.parametrize("fs", [16000, 48000])
def test_third_octave_hybrid_ism_rt_and_rt60_theory(fs):
    geom = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=_multiband_wall_material())
    rir_cfg = RIRConfig(octave_bands_per_octave=3)
    med = Medium(temperature=20.0, humidity=50.0, air_absorption=True)

    sim = Simulator(
        geom,
        fs=fs,
        medium=med,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=2000, time_thres=1.0),
        rir=rir_cfg,
    )
    expected_bands = 19 if fs == 16000 else 22
    assert sim.octave_bands.third is True
    assert sim.octave_bands.n_bands == expected_bands
    assert sim.air_absorption.shape == (expected_bands,)

    res = sim.compute_rir(
        sources=[[1.5, 1.5, 1.5]],
        mics=[[4.5, 3.5, 1.5]],
        return_components=True,
        seed=7,
    )
    assert res.rirs.shape[:2] == (1, 1)
    assert np.all(np.isfinite(res.rirs))
    assert np.max(np.abs(res.ism_rirs)) > 0.0
    assert np.max(np.abs(res.rt_rirs)) > 0.0

    # Geometry rt60_theory respects rir_config.octave_bands_per_octave
    rt60_bands = geom.rt60_theory(medium=med, per_band=True, fs=fs, rir_config=rir_cfg)
    assert rt60_bands.shape == (expected_bands,)
    assert np.all(rt60_bands > 0.0)

    anechoic_rt60 = AnechoicGeometry().rt60_theory(
        medium=med, per_band=True, fs=fs, rir_config=rir_cfg
    )
    assert anechoic_rt60.shape == (expected_bands,)
    assert np.all(anechoic_rt60 == 0.0)


def test_simulator_propagates_octave_bands_to_measured_source_directivity():
    """
    Simulator must propagate its own `octave_bands` to MeasuredDirectivity.sample_rays
    without reading global `pra.constants`, allowing a single MeasuredDirectivity
    instance to work across 1-octave, custom base_freq, and 1/3-octave simulators.
    """
    fs = 16000
    geom = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=_multiband_wall_material())
    src_dir = _make_synthetic_measured_directivity(fs=fs)
    mic_dir = _make_synthetic_measured_directivity(fs=fs)

    # Direct sample_rays with explicit 1/3-octave filterbank (deterministic & stochastic)
    fb_third = RIRConfig(octave_bands_per_octave=3).build_octave_bands(fs)
    rays_det, eng_det = src_dir.sample_rays(128, octave_bands=fb_third)
    assert rays_det.shape == (128, 3)
    assert eng_det.shape == (128, fb_third.n_bands)
    assert np.all(np.isfinite(eng_det)) and np.all(eng_det > 0.0)

    rays_rnd, eng_rnd = src_dir.sample_rays(
        128, rng=np.random.default_rng(0), octave_bands=fb_third
    )
    assert rays_rnd.shape == (128, 3)
    assert eng_rnd.shape == (128, fb_third.n_bands)
    assert np.all(np.isfinite(eng_rnd)) and np.all(eng_rnd > 0.0)

    # Mismatched sampling rate must raise clearly
    fb_48k = RIRConfig(octave_bands_per_octave=3).build_octave_bands(48000)
    with pytest.raises(ValueError, match="sampling rate"):
        src_dir.sample_rays(32, octave_bands=fb_48k)

    # Mutate global constants aggressively: Simulator must ignore them completely
    saved_base = pra.constants.get("octave_bands_base_freq")
    saved_nfft = pra.constants.get("octave_bands_n_fft")
    try:
        pra.constants.set("octave_bands_base_freq", 500.0)
        pra.constants.set("octave_bands_n_fft", 128)

        sim_oct = Simulator(
            geom,
            fs=fs,
            ism=ISMConfig(max_order=1),
            rt=RayTracingConfig(n_rays=1000, time_thres=0.5),
            rir=RIRConfig(octave_bands_base_freq=125.0, octave_bands_per_octave=1),
        )
        sim_third = Simulator(
            geom,
            fs=fs,
            ism=ISMConfig(max_order=1),
            rt=RayTracingConfig(n_rays=1000, time_thres=0.5),
            rir=RIRConfig(octave_bands_base_freq=125.0, octave_bands_per_octave=3),
        )
        sim_custom = Simulator(
            geom,
            fs=fs,
            ism=ISMConfig(max_order=1),
            rt=RayTracingConfig(n_rays=1000, time_thres=0.5),
            rir=RIRConfig(
                octave_bands_base_freq=250.0,
                octave_bands_n_fft=1024,
                octave_bands_per_octave=1,
            ),
        )

        src = Source([1.5, 2.0, 1.5], directivity=src_dir)
        mic = Microphone([4.5, 3.0, 1.5], directivity=mic_dir)

        res_oct = sim_oct.compute_rir(sources=src, mics=mic, seed=11)
        res_third = sim_third.compute_rir(sources=src, mics=mic, seed=11)
        res_custom = sim_custom.compute_rir(sources=src, mics=mic, seed=11)

        for r in (res_oct, res_third, res_custom):
            assert np.all(np.isfinite(r.rirs))
            assert np.max(np.abs(r.rirs)) > 0.0

        # Concurrent reuse of the exact same MeasuredDirectivity across 1-oct and 1/3-oct
        def _run(sim):
            return sim.compute_rir(sources=src, mics=mic, seed=11).rirs

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_oct = pool.submit(_run, sim_oct)
            f_third = pool.submit(_run, sim_third)
            np.testing.assert_array_equal(f_oct.result(), res_oct.rirs)
            np.testing.assert_array_equal(f_third.result(), res_third.rirs)
    finally:
        pra.constants.set("octave_bands_base_freq", saved_base)
        pra.constants.set("octave_bands_n_fft", saved_nfft)


def test_third_octave_dynamic_with_moving_measured_source_and_mic():
    fs = 16000
    duration = 0.4
    geom = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=_multiband_wall_material())
    src_dir = _make_synthetic_measured_directivity(fs=fs)
    mic_dir = _make_synthetic_measured_directivity(fs=fs)

    src_traj = Trajectory(
        times=[0.0, duration],
        positions=[[1.5, 2.0, 1.5], [2.2, 2.0, 1.5]],
        orientations=Rotation.from_euler("z", [[0.0], [40.0]], degrees=True),
    )
    mic_traj = Trajectory(
        times=[0.0, duration],
        positions=[[4.5, 3.0, 1.5], [4.5, 2.5, 1.5]],
        orientations=Rotation.from_euler("z", [[180.0], [150.0]], degrees=True),
    )

    dyn = compute_dynamic(
        geom,
        fs=fs,
        sources=Source(src_traj, directivity=src_dir),
        mics=Microphone(mic_traj, directivity=mic_dir),
        duration=duration,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=800, time_thres=0.5),
        rir=RIRConfig(octave_bands_per_octave=3),
        dynamic=DynamicConfig(update_rate=50.0, rt_max_dist=0.5, rt_max_angle=25.0),
        seed=5,
    )
    sig = np.random.default_rng(0).standard_normal(int(fs * duration))
    out = dyn.render([sig])
    assert out.shape[0] == 1
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) > 0.0


def test_third_octave_with_legacy_signature_custom_directivity():
    """Custom Directivity without `octave_bands` arg on `sample_rays` keeps working."""
    geom = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=_multiband_wall_material())
    res = compute_rir(
        geom,
        fs=16000,
        sources=Source([1.5, 2.0, 1.5], directivity=_LegacySignatureDirectivity()),
        mics=[[4.5, 3.0, 1.5]],
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=500, time_thres=0.5),
        rir=RIRConfig(octave_bands_per_octave=3),
        seed=3,
    )
    assert np.all(np.isfinite(res.rirs))
    assert np.max(np.abs(res.rirs)) > 0.0


@pytest.mark.parametrize("fs", [16000, 48000])
@pytest.mark.parametrize("ir_len", [32, 64, 186])
def test_antoni_third_octave_short_ir_respects_min_n_fft(fs, ir_len):
    """Short IRs (like SOFA HRIRs) must not collapse low 1/3-octave bands to 0 bins."""
    fb = RIRConfig(octave_bands_per_octave=3).build_octave_bands(fs)
    rng = np.random.default_rng(42)
    ir = rng.standard_normal(ir_len)
    # Remove DC and Nyquist so the one-sided 2x factor in energy() is exact.
    ir = ir - ir.mean()
    nyq = (-1.0) ** np.arange(ir_len)
    ir = ir - (np.dot(ir, nyq) / ir_len) * nyq

    band_energies = fb.energy(ir)
    assert band_energies.shape == (fb.n_bands,)
    assert np.all(np.isfinite(band_energies))
    assert np.all(band_energies >= 0.0)
    np.testing.assert_allclose(band_energies.sum(), np.sum(ir**2), rtol=1e-10)

    y_analysis = fb.analysis(ir)
    coeffs, params = fb.wavelet_analysis(ir)
    y_wavelet = fb.wavelet_synthesis(coeffs, params)
    assert y_analysis.shape == (ir_len, fb.n_bands)
    np.testing.assert_allclose(y_analysis, y_wavelet, atol=1e-12)
    np.testing.assert_allclose(y_analysis.sum(axis=-1), ir, atol=1e-12)
