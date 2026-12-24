"""
This test verifies properties of octave band filters.
"""

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.acoustics import magnitude_response_to_minimum_phase

_FS = 16000
_NFFT = 4096
_BASE_FREQ = 125.0

octave_band_objects = [
    pra.OctaveBandsFactory(
        fs=_FS,
        n_fft=_NFFT,
        keep_dc=True,
        base_frequency=_BASE_FREQ,
    ),
    pra.AntoniOctaveFilterBank(
        fs=_FS,
        n_fft=pra.constants.get("octave_bands_n_fft"),
        base_frequency=_BASE_FREQ,
    ),
]


@pytest.mark.parametrize("octave_bands", octave_band_objects)
def test_octave_bands_perfect_reconstruction(octave_bands):
    fs = octave_bands.fs

    np.random.seed(0)
    x = np.random.randn(fs)

    x_bands = octave_bands.analysis(x)

    x_rec = x_bands.sum(axis=-1)

    error = abs(x - x_rec).max()
    print(error)
    assert np.allclose(x, x_rec)


@pytest.mark.parametrize("octave_bands", octave_band_objects)
def test_octave_bands_single_band(octave_bands):
    fs = octave_bands.fs

    np.random.seed(0)
    x = np.random.randn(fs)

    x_bands = octave_bands.analysis(x)

    x_bands_single = [
        octave_bands.analysis(x, band=b) for b in range(octave_bands.n_bands)
    ]
    x_bands_single = np.stack(x_bands_single, axis=-1)

    assert np.allclose(x_bands, x_bands_single)


@pytest.mark.parametrize("octave_bands", octave_band_objects)
def test_octave_bands_multi_band(octave_bands):
    fs = octave_bands.fs

    np.random.seed(0)
    x = np.random.randn(fs)

    x_bands = octave_bands.analysis(x)

    x_bands_multi = octave_bands.analysis(x, band=list(range(octave_bands.n_bands)))

    assert np.allclose(x_bands, x_bands_multi)


def test_octave_bands_interpolation():
    octave_bands = pra.AntoniOctaveFilterBank(fs=_FS, n_fft=256)
    coeffs = np.arange(octave_bands.n_bands)[::-1] + 1

    interpolation_filter = octave_bands.synthesis(
        coeffs, min_phase=False, filter_length=256
    )

    # Compare the energy of the original coefficients to those after filtering.
    expected_energy = np.sum(
        (octave_bands.get_bw() / octave_bands.fs * 2.0) * coeffs**2
    )
    filter_energy = np.sum(octave_bands.energy(interpolation_filter))

    assert abs(expected_energy - filter_energy) < 0.1


def test_energy_preserving_filtering():
    fs = 16000

    prev_keep_dc = pra.constants.get("octave_bands_keep_dc")
    pra.constants.set("octave_bands_keep_dc", True)
    try:
        octave_bands = pra.AntoniOctaveFilterBank(
            fs=fs,
            n_fft=pra.constants.get("octave_bands_n_fft"),
            base_frequency=pra.constants.get("octave_bands_base_freq"),
        )

        # Reads the file containing the Eigenmike's directivity measurements
        eigenmike = pra.MeasuredDirectivityFile("EM32_Directivity", fs=fs)
        ir = eigenmike.impulse_responses[0, 0]

        ir_energy = np.square(ir).sum()
        ir_energy_bands = octave_bands.energy(ir)

        assert abs(ir_energy - ir_energy_bands.sum()) < 1e-3
    finally:
        pra.constants.set("octave_bands_keep_dc", prev_keep_dc)


def test_antoni_analysis_and_combine_bands_match_wavelet():
    """Direct G^2 spectral analysis and combine_bands match wavelet roundtrip."""
    fb = pra.AntoniOctaveFilterBank(fs=16000, n_fft=512, base_frequency=125.0, slope=0)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(5000)

    coeffs, params = fb.wavelet_analysis(x)
    y_wavelet = fb.wavelet_synthesis(coeffs, params)
    y_fast = fb.analysis(x)
    assert np.allclose(y_fast, y_wavelet, atol=1e-10, rtol=1e-10)

    # Single-band, single-element list, subset-band, and 2D batched modes
    for b in range(fb.n_bands):
        assert np.allclose(fb.analysis(x, band=b), y_wavelet[:, b], atol=1e-10)
    assert np.allclose(fb.analysis(x, band=[2]), y_wavelet[:, 2], atol=1e-10)
    assert np.allclose(fb.analysis(x, band=[1, 3]), y_wavelet[:, [1, 3]], atol=1e-10)

    x_batch = rng.standard_normal((3, 5000))
    y_batch = fb.analysis(x_batch)
    assert y_batch.shape == (3, 5000, fb.n_bands)
    assert np.allclose(y_batch[1], fb.analysis(x_batch[1]), atol=1e-12)

    # float32 preserves float32 dtype
    x_f32 = x.astype(np.float32)
    y_f32 = fb.analysis(x_f32)
    assert y_f32.dtype == np.float32
    assert np.allclose(y_f32, y_fast, atol=1e-5, rtol=1e-5)

    # combine_bands on AntoniOctaveFilterBank and base OctaveBandsFactory
    x_bands = rng.standard_normal((fb.n_bands, 5000))
    ref = sum(fb.analysis(x_bands[b], band=b) for b in range(fb.n_bands))
    got = fb.combine_bands(x_bands)
    assert np.allclose(got, ref, atol=1e-10, rtol=1e-10)

    obf = pra.OctaveBandsFactory(fs=16000, n_fft=512, base_frequency=125.0)
    x_bands_obf = rng.standard_normal((obf.n_bands, 1024))
    ref_obf = sum(obf.analysis(x_bands_obf[b], band=b) for b in range(obf.n_bands))
    assert np.allclose(obf.combine_bands(x_bands_obf), ref_obf, atol=1e-10)

    # Empty band list rejected; cached windows are read-only
    with pytest.raises(ValueError):
        fb.analysis(x, band=[])
    G, *_ = fb._make_window_function(16384)
    with pytest.raises(ValueError):
        G[0, 0] = 0.0


def test_octave_bands_factory_energy_is_per_band():
    octave_bands = pra.OctaveBandsFactory(fs=16000, n_fft=512)
    x = np.random.default_rng(0).standard_normal(1000)

    energy = octave_bands.energy(x)

    expected = [
        np.sum(octave_bands.analysis(x, band=b) ** 2)
        for b in range(octave_bands.n_bands)
    ]
    assert energy.shape == (octave_bands.n_bands,)
    np.testing.assert_allclose(energy, expected)


@pytest.mark.parametrize("octave_bands", octave_band_objects)
@pytest.mark.parametrize(
    "coeffs",
    [0.5, np.float32(0.5), np.array(0.5), [0.5], (0.5,), np.array([0.5])],
    ids=["float", "numpy_scalar", "0d_array", "list", "tuple", "1d_array"],
)
def test_octave_bands_flat_coefficient(octave_bands, coeffs):
    """A single coefficient should be repeated for all the bands."""
    ret = octave_bands(coeffs)

    assert len(ret) == octave_bands.n_bands
    assert np.array_equal(ret, np.full(octave_bands.n_bands, 0.5))


@pytest.mark.parametrize("octave_bands", octave_band_objects)
def test_octave_bands_default_coefficient(octave_bands):
    ret = octave_bands()

    assert np.array_equal(ret, np.zeros(octave_bands.n_bands))


@pytest.mark.parametrize("n_fft", [255, 256])
@pytest.mark.parametrize("axis", [0, -1])
def test_magnitude_response_to_minimum_phase(n_fft, axis):
    """A filter that is already minimum phase is recovered from its magnitude."""
    # all the zeros are inside the unit circle
    filters = np.zeros((2, n_fft))
    filters[0, :2] = [1.0, 0.8]
    filters[1, :3] = [1.0, -0.9, 0.5]

    magnitude = np.abs(np.fft.rfft(filters, axis=-1))
    if axis == 0:
        filters, magnitude = filters.T, magnitude.T

    result = magnitude_response_to_minimum_phase(magnitude, n_fft, axis=axis)
    np.testing.assert_allclose(result, filters, atol=1e-10)
