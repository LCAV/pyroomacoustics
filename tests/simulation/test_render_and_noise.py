# Tests for decoupled RIRResult propagation/rendering and stateless Noise API.
import copy
import dataclasses
import math
import pickle

import numpy as np
import pytest
from scipy import signal as sp_signal

import pyroomacoustics as pra
from pyroomacoustics.directivities import (
    Cardioid,
    CardioidFamily,
    DirectionVector,
    Omnidirectional,
)
from pyroomacoustics.simulation import (
    AnechoicGeometry,
    ColoredNoise,
    DiffuseNoise,
    ISMConfig,
    Medium,
    Microphone,
    Noise,
    RenderResult,
    ShoeBoxGeometry,
    Simulator,
    Source,
    WhiteNoise,
    compute_power,
    compute_rms,
    compute_snr,
    mix_signal_noise,
    scale_signal,
)


def test_snr_and_scaling_utilities():
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((2, 4000))
    sig[1] *= 0.25  # 12 dB quieter on channel 1
    noz = rng.standard_normal((2, 4000))

    assert np.isclose(compute_rms(sig) ** 2, compute_power(sig))
    assert compute_power(np.zeros(0)) == 0.0
    assert compute_snr(np.zeros(10), noz) == -float("inf")
    assert compute_snr(sig, np.zeros_like(sig)) == float("inf")

    for target_snr in (-5.0, 0.0, 10.0, 30.0):
        scaled = scale_signal(noz, sig, -target_snr)
        assert np.isclose(compute_snr(sig, scaled), target_snr, atol=1e-10)

        mix1 = mix_signal_noise(sig, noz, target_snr, scale_noise=True)
        assert np.isclose(compute_snr(sig, mix1 - sig), target_snr, atol=1e-10)

        mix2 = mix_signal_noise(sig, noz, target_snr, scale_noise=False)
        assert np.isclose(compute_snr(mix2 - noz, noz), target_snr, atol=1e-10)

    # ref_channel preserves inter-channel level ratio while achieving exact SNR on ref_channel
    scaled_ch0 = scale_signal(noz, sig, -12.0, ref_channel=0)
    assert np.isclose(compute_snr(sig[0], scaled_ch0[0]), 12.0, atol=1e-10)
    orig_ratio = compute_rms(noz[1]) / compute_rms(noz[0])
    new_ratio = compute_rms(scaled_ch0[1]) / compute_rms(scaled_ch0[0])
    assert np.isclose(new_ratio, orig_ratio, rtol=1e-12)

    # Error cases
    with pytest.raises(ValueError, match="zero-energy"):
        scale_signal(np.zeros(100), sig[0], 10.0)
    with pytest.raises(ValueError, match="zero-energy"):
        scale_signal(noz[0], np.zeros(100), 10.0)
    with pytest.raises(ValueError, match="same shape"):
        mix_signal_noise(sig[0], sig, 10.0)


def test_decoupled_convolve_custom_mix_and_render():
    fs = 16000
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3))
    sim = Simulator(geo, fs=fs, ism=ISMConfig(max_order=2))
    srcs = [Source([1.2, 1.5, 1.2]), Source([4.5, 3.5, 1.8])]
    mics = [Microphone([2.5, 2.5, 1.5]), Microphone([2.6, 2.5, 1.5])]
    res = sim.compute_rir(srcs, mics)

    assert res.mic_positions is not None
    assert res.mic_positions.shape == (2, 3)
    assert res.speed_of_sound == sim.medium.speed_of_sound
    assert res.has_directional_mics is False

    rng = np.random.default_rng(12)
    s0 = rng.standard_normal(4000) * 0.5
    s1 = rng.standard_normal(3000) * 2.0

    # Stage 1: pure linear propagation (no rescaling, no noise)
    premix = res.convolve([s0, s1], delays=[0.0, 0.02])
    assert premix.shape[0] == 2
    assert premix.shape[1] == 2

    # render() default = plain sum, zero unrequested rescaling
    clean = res.render([s0, s1], delays=[0.0, 0.02])
    np.testing.assert_allclose(clean, premix.sum(axis=0))

    # return_details=True with no noise -> noise is None
    det_clean = res.render([s0, s1], delays=[0.0, 0.02], return_details=True)
    assert isinstance(det_clean, RenderResult)
    assert det_clean.noise is None
    np.testing.assert_array_equal(det_clean.mix, det_clean.clean_mix)
    np.testing.assert_array_equal(det_clean.premix, premix)

    # Empty noise sequence behaves like no noise in render()
    det_empty = res.render([s0, s1], delays=[0.0, 0.02], noise=[], return_details=True)
    assert det_empty.noise is None
    np.testing.assert_array_equal(det_empty.mix, clean)

    # render() with noise does NOT rescale clean sources!
    det_noisy = res.render(
        [s0, s1],
        delays=[0.0, 0.02],
        noise=WhiteNoise(snr=10.0),
        seed=99,
        return_details=True,
    )
    assert det_noisy.noise is not None
    np.testing.assert_array_equal(det_noisy.premix, premix)
    np.testing.assert_array_equal(det_noisy.clean_mix, clean)
    np.testing.assert_allclose(det_noisy.mix, det_noisy.clean_mix + det_noisy.noise)
    assert np.isclose(
        compute_snr(det_noisy.clean_mix, det_noisy.noise), 10.0, atol=1e-10
    )

    # Custom mixing workflow: SIR scaling on premix -> add_noise()
    scaled_s1 = scale_signal(premix[1], premix[0], -6.0, ref_channel=0)
    custom_clean = premix[0] + scaled_s1
    assert np.isclose(compute_snr(premix[0, 0], scaled_s1[0]), 6.0, atol=1e-10)
    noisy_custom, noz_custom = res.add_noise(
        custom_clean, DiffuseNoise(snr=12.0), seed=42, return_noise=True
    )
    assert noz_custom is not None
    np.testing.assert_allclose(noisy_custom, custom_clean + noz_custom)
    assert np.isclose(compute_snr(custom_clean, noz_custom), 12.0, atol=1e-10)

    # RenderResult equality and pickle / deepcopy round-trip
    assert det_noisy == copy.deepcopy(det_noisy)
    assert det_noisy == pickle.loads(pickle.dumps(det_noisy))
    assert det_noisy != det_clean
    assert det_noisy != object()


def test_white_noise_modes_and_multiple_noises():
    rng = np.random.default_rng(5)
    sig = rng.standard_normal((3, 8000))

    # Default (unit RMS)
    n_unit = WhiteNoise().generate(sig, seed=1)
    assert n_unit.shape == sig.shape
    assert np.isclose(compute_rms(n_unit), 1.0, atol=1e-12)

    # Absolute RMS & level_db & zero RMS
    n_rms = WhiteNoise(rms=0.05).generate(sig, seed=1)
    assert np.isclose(compute_rms(n_rms), 0.05, atol=1e-12)

    n_zero = WhiteNoise(rms=0.0).generate(sig, seed=1)
    np.testing.assert_array_equal(n_zero, np.zeros_like(sig))

    n_db = WhiteNoise(level_db=-20.0).generate(sig, seed=1)
    assert np.isclose(compute_rms(n_db), 0.1, atol=1e-12)

    # SNR with ref_mic=1
    sig_uneven = sig.copy()
    sig_uneven[1] *= 0.2
    n_ref1 = WhiteNoise(snr=15.0, ref_mic=1).generate(sig_uneven, seed=2)
    assert np.isclose(compute_snr(sig_uneven[1], n_ref1[1]), 15.0, atol=1e-10)

    # Multiple noises combined in render(): independent draws, ~3 dB combined drop
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3))
    res = Simulator(geo, fs=16000, ism=ISMConfig(max_order=1)).compute_rir(
        [Source([1.0, 1.0, 1.5])],
        [Microphone([3.0, 2.0, 1.5]), Microphone([3.1, 2.0, 1.5])],
    )
    dry = rng.standard_normal(16000)
    det = res.render(
        dry,
        noise=[DiffuseNoise(snr=13.0), WhiteNoise(snr=13.0)],
        seed=123,
        return_details=True,
    )
    # Deterministic repeat
    det2 = res.render(
        dry,
        noise=[DiffuseNoise(snr=13.0), WhiteNoise(snr=13.0)],
        seed=123,
        return_details=True,
    )
    assert det == det2
    # Sum of two uncorrelated +13 dB noises has ~10 dB combined SNR
    assert abs(compute_snr(det.clean_mix, det.noise) - 10.0) < 0.3


@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0, -1.0])
def test_colored_noise_spectral_slope_and_f_min(beta):
    fs = 16000
    n_samples = fs * 8
    sig = np.ones((2, n_samples), dtype=np.float64)

    cn = ColoredNoise(beta=beta, rms=0.5)
    noz = cn.generate(sig, fs=fs, seed=42)
    assert noz.shape == sig.shape
    assert np.isclose(compute_rms(noz), 0.5, atol=1e-12)
    # Zero DC offset when beta != 0
    if beta != 0.0:
        assert np.allclose(np.mean(noz, axis=-1), 0.0, atol=1e-10)

    # Estimate PSD slope via Welch across mid-band [200 Hz, 6000 Hz]
    freqs, psd = sp_signal.welch(noz[0], fs=fs, nperseg=1024)
    band = (freqs >= 200.0) & (freqs <= 6000.0)
    slope, _ = np.polyfit(np.log10(freqs[band]), np.log10(psd[band]), 1)
    assert abs(slope - (-beta)) < 0.15, f"Expected slope {-beta}, got {slope:.3f}"

    # f_min clamps low-frequency roll-off for brown noise (beta=2)
    if beta == 2.0:
        cn_shelf = ColoredNoise(beta=2.0, f_min=500.0, rms=1.0)
        noz_shelf = cn_shelf.generate(sig[0], fs=fs, seed=7)
        assert np.isclose(compute_rms(noz_shelf), 1.0, atol=1e-12)
        f_s, p_s = sp_signal.welch(noz_shelf, fs=fs, nperseg=1024)
        low_pwr = np.mean(p_s[(f_s >= 50.0) & (f_s <= 250.0)])
        knee_pwr = np.mean(p_s[(f_s >= 400.0) & (f_s <= 500.0)])
        # Shelf should keep low frequencies near the knee instead of +20 dB/decade blowup
        assert abs(10.0 * np.log10(low_pwr / knee_pwr)) < 3.0

        with pytest.raises(ValueError, match="fs"):
            cn_shelf.generate(sig[0], seed=7)


@pytest.mark.parametrize(
    "field,dist,use_cholesky,smooth_filters",
    [
        ("spherical", 0.05, False, True),
        ("spherical", 0.15, False, True),
        ("spherical", 0.15, True, True),
        ("spherical", 0.30, False, False),
        ("cylindrical", 0.05, False, True),
        ("cylindrical", 0.15, False, True),
        ("cylindrical", 0.15, True, True),
    ],
)
def test_diffuse_noise_spherical_and_cylindrical_coherence(
    field, dist, use_cholesky, smooth_filters
):
    fs = 16000
    c = 343.0
    n_fft = 512
    n_samples = fs * 25
    mic_positions = np.array([[0.0, 0.0, 0.0], [dist, 0.0, 0.0]], dtype=np.float64)

    rng = np.random.default_rng(10)
    sig = rng.standard_normal((2, n_samples))

    dn = DiffuseNoise(
        snr=10.0,
        field=field,
        n_fft=n_fft,
        use_cholesky=use_cholesky,
        smooth_filters=smooth_filters,
    )
    noz = dn.generate(
        sig, mic_positions=mic_positions, fs=fs, speed_of_sound=c, seed=42
    )

    assert noz.shape == sig.shape
    assert np.isclose(compute_snr(sig, noz), 10.0, atol=1e-10)

    # Measure empirical coherence with a longer analysis window (Mirabilii et al.)
    n_fft_a = 1024
    dn_a = DiffuseNoise(field=field, n_fft=n_fft_a)
    coh_theory = dn_a.compute_coherence_theory(mic_positions, fs, c)
    coh_emp = dn_a.compute_coherence_empirical(noz, fs=fs)

    # Verify first zero crossing of spherical sinc(2 f d / c) at f = c / (2 d)
    if field == "spherical":
        f_zero = c / (2.0 * dist)
        if f_zero < fs / 2.0:
            k_zero = int(round(f_zero * n_fft_a / fs))
            assert abs(coh_theory[k_zero, 0, 1]) < 0.05

    mse_db = 10.0 * np.log10(np.mean(np.abs(coh_theory - coh_emp) ** 2))
    assert (
        mse_db < -20.0
    ), f"Coherence MSE too high ({mse_db:.1f} dB) for {field}, d={dist}"


@pytest.mark.parametrize("padding", ["none", "repeat", "reflect"])
def test_diffuse_noise_envelope_shaping_and_colocated_mics(padding):
    fs = 16000
    rng = np.random.default_rng(3)
    env = rng.standard_normal(4000)
    sig = rng.standard_normal((2, 12000))
    mics = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64)

    dn = DiffuseNoise(snr=8.0, signal=env, padding=padding, n_fft=256)
    noz = dn.generate(sig, mic_positions=mics, fs=fs, seed=11)
    assert noz.shape == sig.shape
    assert np.isclose(compute_snr(sig, noz), 8.0, atol=1e-10)
    if padding == "none":
        # Trailing region well after env ends should have near-zero energy
        assert compute_rms(noz[:, 8000:]) < 1e-6

    # Co-located mics (d == 0 -> singular coherence matrix): EVD & Cholesky fallback both work
    mics_coloc = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    for use_chol in (False, True):
        noz_c = DiffuseNoise(rms=1.0, use_cholesky=use_chol).generate(
            sig, mic_positions=mics_coloc, fs=fs, seed=5
        )
        assert np.all(np.isfinite(noz_c))
        corr = np.corrcoef(noz_c[0], noz_c[1])[0, 1]
        assert corr > 0.99


def test_diffuse_noise_directional_microphone_check():
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3))
    src = [Source([1.0, 1.0, 1.5])]
    dry = np.random.default_rng(0).standard_normal(4000)

    # 1. Directional mic -> DiffuseNoise raises ValueError by default
    dir_mics = [
        Microphone([3.0, 2.0, 1.5], directivity=Cardioid(DirectionVector(0.0, 90.0))),
        Microphone([3.1, 2.0, 1.5]),
    ]
    res_dir = Simulator(geo, fs=16000, ism=ISMConfig(max_order=1)).compute_rir(
        src, dir_mics
    )
    assert res_dir.has_directional_mics is True
    with pytest.raises(ValueError, match="omnidirectional"):
        res_dir.render(dry, noise=DiffuseNoise(snr=10.0), seed=0)

    # Override allow_directional=True works
    out_ok = res_dir.render(
        dry, noise=DiffuseNoise(snr=10.0, allow_directional=True), seed=0
    )
    assert out_ok.shape[0] == 2

    # 2. Explicit Omnidirectional() directivity is NOT flagged as directional
    omni_mics = [
        Microphone([3.0, 2.0, 1.5], directivity=Omnidirectional()),
        Microphone([3.1, 2.0, 1.5], directivity=Omnidirectional()),
    ]
    res_omni = Simulator(geo, fs=16000, ism=ISMConfig(max_order=1)).compute_rir(
        src, omni_mics
    )
    assert res_omni.has_directional_mics is False
    out_omni = res_omni.render(dry, noise=DiffuseNoise(snr=10.0), seed=0)
    assert out_omni.shape[0] == 2

    # 3. Legacy Room.to_rir_result() propagates mic_positions, c, and has_directional_mics
    legacy = pra.ShoeBox([5.0, 4.0, 3.0], fs=16000, max_order=1)
    legacy.add_source([1.0, 1.0, 1.5])
    legacy.add_microphone_array(
        np.array([[3.0, 3.1], [2.0, 2.0], [1.5, 1.5]]),
        directivity=Cardioid(DirectionVector(0.0, 90.0)),
    )
    legacy.compute_rir()
    leg_res = legacy.to_rir_result()
    assert leg_res.has_directional_mics is True
    assert leg_res.mic_positions.shape == (2, 3)
    with pytest.raises(ValueError, match="omnidirectional"):
        leg_res.render(dry, noise=DiffuseNoise(snr=10.0), seed=0)


def test_custom_noise_subclass_and_validation_errors():
    class ConstantToneNoise(Noise):
        def __init__(self, freq_hz: float, **kwargs):
            super().__init__(**kwargs)
            self.freq_hz = freq_hz

        def _generate_raw(
            self,
            shape,
            *,
            rng,
            mic_positions,
            fs,
            speed_of_sound,
            has_directional_mics,
        ):
            t = np.arange(shape[-1], dtype=np.float64) / (fs or 16000.0)
            tone = np.sin(2.0 * np.pi * self.freq_hz * t)
            return np.broadcast_to(tone, shape).copy()

    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3))
    res = Simulator(geo, fs=16000, ism=ISMConfig(max_order=1)).compute_rir(
        [Source([1.0, 1.0, 1.5])], [Microphone([3.0, 2.0, 1.5])]
    )
    dry = np.random.default_rng(1).standard_normal(4000)
    det = res.render(dry, noise=ConstantToneNoise(440.0, snr=12.0), return_details=True)
    assert np.isclose(compute_snr(det.clean_mix, det.noise), 12.0, atol=1e-10)

    # Validation errors
    with pytest.raises(ValueError, match="At most one"):
        WhiteNoise(snr=10.0, rms=0.1)
    with pytest.raises(ValueError, match="At most one"):
        WhiteNoise(rms=0.1, level_db=-20.0)
    with pytest.raises(ValueError, match="ref_mic"):
        WhiteNoise(rms=0.1, ref_mic=0)
    with pytest.raises(ValueError, match="field"):
        DiffuseNoise(field="planar")
    with pytest.raises(ValueError, match="padding"):
        DiffuseNoise(padding="wrap")
    with pytest.raises(ValueError, match="n_fft"):
        DiffuseNoise(n_fft=511)
    with pytest.raises(ValueError, match="hop"):
        DiffuseNoise(n_fft=512, hop=0)
    with pytest.raises(TypeError, match="Noise"):
        res.render(dry, noise="white")
    with pytest.raises(TypeError, match="Noise"):
        res.render(dry, noise=[WhiteNoise(), 123])
    with pytest.raises(ValueError, match="mic_positions"):
        DiffuseNoise(snr=10.0).generate(np.ones((2, 1000)), fs=16000, seed=0)
    with pytest.raises(ValueError, match="fs"):
        DiffuseNoise(snr=10.0).generate(
            np.ones((2, 1000)),
            mic_positions=np.array([[0, 0, 0], [0.1, 0, 0]], dtype=float),
            seed=0,
        )


def test_render_non_aliasing_and_direct_noise_helpers():
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3))
    res = Simulator(geo, fs=16000, ism=ISMConfig(max_order=1)).compute_rir(
        [Source([1.0, 1.0, 1.5])],
        [Microphone([3.0, 2.0, 1.5]), Microphone([3.1, 2.0, 1.5])],
    )
    dry = np.random.default_rng(7).standard_normal(2000)

    # RenderResult.mix must NOT alias clean_mix when noise=None or noise=[]
    for noz_arg in (None, []):
        det = res.render(dry, noise=noz_arg, return_details=True)
        assert det.mix is not det.clean_mix
        orig = det.clean_mix.copy()
        det.mix[:] *= 3.0
        np.testing.assert_array_equal(det.clean_mix, orig)

    # Direct generate_noise & add_noise coverage
    clean = res.render(dry)
    noz_empty = res.generate_noise(clean, [])
    np.testing.assert_array_equal(noz_empty, np.zeros_like(clean))

    with pytest.raises(TypeError, match="Noise"):
        res.generate_noise(clean, None)

    out_none = res.add_noise(clean, None)
    assert out_none is not clean
    np.testing.assert_array_equal(out_none, clean)

    out_empty, noz_none = res.add_noise(clean, [], return_noise=True)
    assert noz_none is None
    assert out_empty is not clean

    out_single = res.add_noise(clean, WhiteNoise(snr=15.0), seed=9)
    assert np.isclose(compute_snr(clean, out_single - clean), 15.0, atol=1e-10)

    # Wrong shape & non-finite clean_mix rejected
    with pytest.raises(ValueError, match="shape"):
        res.generate_noise(clean[0], WhiteNoise())
    bad = clean.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        res.generate_noise(bad, [])
    with pytest.raises(ValueError, match="finite"):
        res.add_noise(bad, None)


def test_diffuse_noise_3d_non_coplanar_tetrahedron_and_vertical_mics():
    fs = 16000
    c = 343.0
    # Regular tetrahedron of edge length d = 0.25 m (strictly non-coplanar in 3D).
    d = 0.25
    tet_mics = np.array(
        [
            [0.0, 0.0, 0.0],
            [d, 0.0, 0.0],
            [0.5 * d, 0.5 * math.sqrt(3.0) * d, 0.0],
            [0.5 * d, d / (2.0 * math.sqrt(3.0)), d * math.sqrt(2.0 / 3.0)],
        ],
        dtype=np.float64,
    )

    for field in ("spherical", "cylindrical"):
        for use_chol in (False, True):
            dn = DiffuseNoise(field=field, n_fft=512, use_cholesky=use_chol)
            coh = dn.compute_coherence_theory(tet_mics, fs, c)
            # Every frequency bin's coherence matrix must be PSD (min eigenvalue >= -1e-12)
            eigvals = np.linalg.eigvalsh(coh)
            assert (
                float(np.min(eigvals)) >= -1e-12
            ), f"Non-PSD coherence matrix for {field}: min eig={np.min(eigvals)}"
            # Filter matrix G must satisfy G @ G^H == coh across all frequency bins
            G = dn.make_filters(tet_mics, fs, c)
            recon = np.einsum("fij,fkj->fik", G, G.conj())
            np.testing.assert_allclose(recon, coh, atol=1e-10)

    # Vertical mic pair (same x, y, different z): cylindrical coherence MUST be 1.0 everywhere
    vert_mics = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], dtype=np.float64)
    dn_cyl = DiffuseNoise(field="cylindrical", n_fft=256)
    coh_v = dn_cyl.compute_coherence_theory(vert_mics, fs, c)
    np.testing.assert_allclose(coh_v, np.ones_like(coh_v), atol=1e-12)
    noz_v = dn_cyl.generate(
        np.ones((2, 8000)), mic_positions=vert_mics, fs=fs, speed_of_sound=c, seed=3
    )
    assert np.corrcoef(noz_v[0], noz_v[1])[0, 1] > 0.99


def test_diffuse_noise_hop_stationarity_and_envelope_edge_cases():
    fs = 16000
    mics = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64)

    # hop == n_fft and non-COLA hops rejected upfront
    with pytest.raises(ValueError, match="hop"):
        DiffuseNoise(n_fft=512, hop=512)
    with pytest.raises(ValueError, match="COLA"):
        DiffuseNoise(n_fft=512, hop=300)

    # 50% overlap (hop = n_fft // 2) must have flat stationary variance (no 3 dB ripple!)
    n_fft = 512
    hop = n_fft // 2
    dn50 = DiffuseNoise(rms=1.0, n_fft=n_fft, hop=hop)
    noz50 = dn50.generate(np.ones((2, fs * 20)), mic_positions=mics, fs=fs, seed=42)
    # Reshape into blocks of length `hop` and compare variance across phase offsets
    n_blocks = noz50.shape[1] // hop
    phase_var = np.mean(noz50[0, : n_blocks * hop].reshape(n_blocks, hop) ** 2, axis=0)
    ripple_db = 10.0 * np.log10(np.max(phase_var) / np.min(phase_var))
    assert (
        ripple_db < 1.0
    ), f"Excessive WOLA variance ripple at 50% overlap: {ripple_db:.2f} dB"

    # Envelope longer than target, shorter than n_fft, all-zero rejected, 1D signal
    rng = np.random.default_rng(4)
    long_env = rng.standard_normal(20000)
    short_env = rng.standard_normal(64)
    noz_long = DiffuseNoise(rms=0.5, signal=long_env, n_fft=256).generate(
        np.ones((2, 4000)), mic_positions=mics, fs=fs, seed=1
    )
    assert noz_long.shape == (2, 4000)
    assert np.isclose(compute_rms(noz_long), 0.5, atol=1e-12)

    noz_short = DiffuseNoise(
        rms=0.5, signal=short_env, padding="repeat", n_fft=256
    ).generate(np.ones((2, 2000)), mic_positions=mics, fs=fs, seed=1)
    assert noz_short.shape == (2, 2000)
    assert np.isclose(compute_rms(noz_short), 0.5, atol=1e-12)

    with pytest.raises(ValueError, match="non-zero"):
        DiffuseNoise(rms=1.0, signal=np.zeros(1000))

    # 1D signal works with and without explicit mic_positions
    noz_1d = DiffuseNoise(rms=0.25, n_fft=256).generate(np.ones(2000), fs=fs, seed=2)
    assert noz_1d.shape == (2000,)
    assert np.isclose(compute_rms(noz_1d), 0.25, atol=1e-12)

    # Empirical coherence works on very quiet signals (no 1e-30 floor collapse)
    quiet = noz50 * 1e-20
    coh_q = dn50.compute_coherence_empirical(quiet, fs=fs)
    np.testing.assert_allclose(np.real(coh_q[:, 0, 0]), 1.0, atol=1e-10)


def test_colored_noise_edge_cases_and_anechoic_metadata():
    fs = 16000
    # Odd length, n=1, n=0, violet (beta=-2), large beta (no overflow)
    for length in (1001, 1):
        out = ColoredNoise(beta=-2.0, rms=0.3).generate(np.ones(length), fs=fs, seed=1)
        assert out.shape == (length,)
        assert np.all(np.isfinite(out))
        assert np.isclose(compute_rms(out), 0.3, atol=1e-12)

    empty = ColoredNoise(beta=1.0, rms=0.3).generate(np.zeros((2, 0)), fs=fs, seed=1)
    assert empty.shape == (2, 0)

    big_beta = ColoredNoise(beta=200.0, rms=1.0).generate(np.ones(1024), fs=fs, seed=2)
    assert np.all(np.isfinite(big_beta))
    assert np.isclose(compute_rms(big_beta), 1.0, atol=1e-12)

    # beta=0 with f_min still validates fs even on empty signal
    with pytest.raises(ValueError, match="fs"):
        ColoredNoise(beta=0.0, f_min=100.0).generate(np.ones(100))
    with pytest.raises(ValueError, match="fs"):
        ColoredNoise(beta=0.0, f_min=100.0).generate(np.zeros((2, 0)))

    # AnechoicGeometry + CardioidFamily(p=1.0) metadata propagation
    an = AnechoicGeometry()
    mics = [
        Microphone(
            [1.0, 0.0, 0.0],
            directivity=CardioidFamily(DirectionVector(0.0, 0.0), p=1.0),
        ),
        Microphone([1.1, 0.0, 0.0]),
    ]
    res_an = Simulator(an, fs=fs, medium=Medium(c=340.0)).compute_rir(
        [Source([0.0, 0.0, 0.0])], mics
    )
    assert res_an.has_directional_mics is False
    assert res_an.speed_of_sound == 340.0
    assert res_an.mic_positions.shape == (2, 3)
    dry = np.random.default_rng(0).standard_normal(2000)
    out = res_an.render(dry, noise=ColoredNoise(beta=1.0, snr=10.0), seed=4)
    assert out.shape[0] == 2


def test_snr_utilities_complex_overflow_bool_and_repr_eq():
    # Complex arrays preserve imaginary energy
    c_sig = np.array([1j, -1j, 1j, -1j], dtype=np.complex128)
    c_noz = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.complex128)
    assert np.isclose(compute_power(c_sig), 1.0)
    assert np.isclose(compute_rms(c_sig), 1.0)
    assert np.isclose(compute_snr(c_sig, c_noz), 0.0)
    scaled_c = scale_signal(c_noz, c_sig, -10.0)
    assert np.isclose(compute_snr(c_sig, scaled_c), 10.0, atol=1e-10)
    with pytest.raises(TypeError, match="real-valued"):
        WhiteNoise().generate(c_sig)

    # 0/0 -> nan; tiny floats don't underflow
    assert math.isnan(compute_snr(np.zeros(10), np.zeros(10)))
    tiny = np.full(100, 1e-200, dtype=np.float64)
    assert np.isclose(compute_rms(tiny), 1e-200)

    # bool snr_db rejected in mix_signal_noise for both scale_noise=True and False
    s = np.ones(100)
    n = np.ones(100)
    with pytest.raises(TypeError, match="snr_db"):
        mix_signal_noise(s, n, True, scale_noise=True)
    with pytest.raises(TypeError, match="snr_db"):
        mix_signal_noise(s, n, True, scale_noise=False)

    # ref_mic validation runs even on empty signal
    with pytest.raises(IndexError, match="ref_mic"):
        WhiteNoise(snr=10.0, ref_mic=5).generate(np.zeros((2, 0)))

    # Frozen dataclass immutability, replace(), __repr__, and __eq__ on Noise classes
    wn = WhiteNoise(snr=10.0)
    assert wn == WhiteNoise(snr=10.0)
    assert wn != WhiteNoise(rms=0.1)
    assert "WhiteNoise(" in repr(wn) and "snr=10.0" in repr(wn)
    with pytest.raises(dataclasses.FrozenInstanceError):
        wn.snr = 5.0
    assert dataclasses.replace(wn, snr=5.0) == WhiteNoise(snr=5.0)
    assert hash(wn) == hash(WhiteNoise(snr=10.0))

    cn = ColoredNoise(beta=2.0, f_min=50.0)
    assert cn == ColoredNoise(beta=2.0, f_min=50.0)
    assert "ColoredNoise(" in repr(cn)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cn.beta = 1.0
    assert dataclasses.replace(cn, snr=12.0) == ColoredNoise(
        beta=2.0, snr=12.0, f_min=50.0
    )

    dn = DiffuseNoise(field="cylindrical", snr=5.0)
    assert dn == DiffuseNoise(field="cylindrical", snr=5.0)
    assert "DiffuseNoise(" in repr(dn)
    with pytest.raises(dataclasses.FrozenInstanceError):
        dn.n_fft = 256
    assert dataclasses.replace(dn, snr=15.0) == DiffuseNoise(
        field="cylindrical", snr=15.0
    )


def test_legacy_room_simulate_backwards_compatibility():
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(4000)

    # 1. Mixed active + silent source with snr: sigma2_awgn matches n_active (not S)
    room = pra.ShoeBox(
        [6.0, 5.0, 3.0], fs=16000, max_order=1, materials=pra.Material(0.3)
    )
    room.add_source([1.0, 1.5, 1.2], signal=sig)
    room.add_source([4.5, 3.5, 1.8], signal=None)
    room.add_microphone_array(np.array([[2.5, 3.5], [2.5, 2.0], [1.5, 1.5]]))
    premix = room.simulate(snr=10.0, reference_mic=0, return_premix=True)
    assert np.isclose(room.sigma2_awgn, 10.0 ** (-10.0 / 10.0) * 1)
    assert premix.shape[0] == 2
    assert np.all(np.isfinite(room.mic_array.signals))

    # 2. callback_mix resets sigma2_awgn to None
    room.simulate(snr=10.0, callback_mix=lambda pm: np.sum(pm, axis=0) * 0.5)
    assert room.sigma2_awgn is None

    # 3. Pre-set sigma2_awgn works; negative raises
    room.sigma2_awgn = 1e-4
    room.simulate()
    assert np.all(np.isfinite(room.mic_array.signals))
    room.sigma2_awgn = -1.0
    with pytest.raises(ValueError, match="sigma2_awgn"):
        room.simulate()

    # 4. Invalid reference_mic / snr rejected
    room.sigma2_awgn = None
    with pytest.raises(TypeError, match="reference_mic"):
        room.simulate(snr=10.0, reference_mic=True)
    with pytest.raises(ValueError, match="reference_mic"):
        room.simulate(snr=10.0, reference_mic=5)
    with pytest.raises(ValueError, match="snr"):
        room.simulate(snr=float("nan"))
