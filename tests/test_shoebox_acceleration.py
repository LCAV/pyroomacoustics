"""Targeted unit tests for ShoeBox acceleration components and edge cases."""

import numpy as np
import pytest
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve

import pyroomacoustics as pra
from pyroomacoustics.simulation.rt import (
    directional_sequence,
    interp_hist,
    poisson_sequence,
)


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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiband_rir_builder_matches_single_band_and_validates(dtype):
    """2D multi-band rir_builder matches 1D loop, single/multi-thread, and validates inputs."""
    rng = np.random.default_rng(12)
    fs = 16000
    fdl = 81
    lut_gran = 20
    n_bands = 7
    n_times = 5000

    times = rng.uniform(0.01, 0.4, size=n_times).astype(dtype)
    alphas = rng.standard_normal((n_bands, n_times)).astype(dtype)
    rir_len = int(np.ceil(times.max() * fs)) + fdl + 10

    rir_1d_loop = np.zeros((n_bands, rir_len), dtype=dtype)
    for b in range(n_bands):
        pra.libroom.rir_builder(rir_1d_loop[b], times, alphas[b], fs, fdl, lut_gran, 4)

    rir_2d_1t = np.zeros((n_bands, rir_len), dtype=dtype)
    pra.libroom.rir_builder(rir_2d_1t, times, alphas, fs, fdl, lut_gran, 1)

    rir_2d_4t = np.zeros((n_bands, rir_len), dtype=dtype)
    pra.libroom.rir_builder(rir_2d_4t, times, alphas, fs, fdl, lut_gran, 4)

    tol = 1e-5 if dtype == np.float32 else 1e-12
    assert np.allclose(rir_2d_1t, rir_1d_loop, atol=tol, rtol=tol)
    assert np.allclose(rir_2d_4t, rir_1d_loop, atol=tol, rtol=tol)

    # Empty input must be a clean no-op
    empty_t = np.zeros(0, dtype=dtype)
    empty_a = np.zeros((n_bands, 0), dtype=dtype)
    pra.libroom.rir_builder(rir_2d_4t, empty_t, empty_a, fs, fdl, lut_gran, 4)

    # fdl == 1 must not divide by zero or poison LUT cache with NaN
    rir_fdl1 = np.zeros(rir_len, dtype=dtype)
    pra.libroom.rir_builder(rir_fdl1, times[:10], alphas[0, :10], fs, 1, 1, 1)
    assert np.all(np.isfinite(rir_fdl1))

    # Non-C-contiguous and read-only output arrays must be rejected (no silent copy loss)
    f_order = np.asfortranarray(np.zeros((n_bands, rir_len), dtype=dtype))
    with pytest.raises(RuntimeError):
        pra.libroom.rir_builder(f_order, times, alphas, fs, fdl, lut_gran, 1)

    ro_out = np.zeros(rir_len, dtype=dtype)
    ro_out.setflags(write=False)
    with pytest.raises(RuntimeError):
        pra.libroom.rir_builder(ro_out, times, alphas[0], fs, fdl, lut_gran, 1)

    # Invalid dtype, lut_gran=0, 2D time, and NaN time must raise RuntimeError
    with pytest.raises(RuntimeError):
        pra.libroom.rir_builder(
            np.zeros(rir_len, dtype=np.int32), times, alphas[0], fs, fdl, lut_gran, 1
        )
    with pytest.raises(RuntimeError):
        pra.libroom.rir_builder(
            np.zeros(rir_len, dtype=dtype), times, alphas[0], fs, fdl, 0, 1
        )
    with pytest.raises(RuntimeError):
        pra.libroom.rir_builder(
            np.zeros(rir_len, dtype=dtype),
            times.reshape(-1, 1),
            alphas[0],
            fs,
            fdl,
            lut_gran,
            1,
        )
    bad_times = times.copy()
    bad_times[5] = np.nan
    with pytest.raises(RuntimeError):
        pra.libroom.rir_builder(
            np.zeros(rir_len, dtype=dtype), bad_times, alphas[0], fs, fdl, lut_gran, 1
        )


def test_fractional_delay_and_delay_sum_edge_cases():
    """Verify fractional_delay clamping, fdl=0/1, delay_sum threading, and validation."""
    fdl = 81
    lut_gran = 20

    # Slight overshoot above +1.0 must clamp smoothly to bin 0 (not jump to bin 1)
    d_edge = np.array([1.0, 1.0001, -1.0, -1.0001], dtype=np.float64)
    out = np.zeros((4, fdl), dtype=np.float64)
    pra.libroom.fractional_delay(out, d_edge, lut_gran, 1)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[0], out[1], atol=1e-12)
    assert np.allclose(out[2], out[3], atol=1e-12)

    # out.shape[1] == 0 must return cleanly without unsigned underflow
    out_empty = np.zeros((4, 0), dtype=np.float32)
    pra.libroom.fractional_delay(out_empty, d_edge.astype(np.float32), lut_gran, 1)

    # Non-contiguous output and 2D time rejected
    with pytest.raises(RuntimeError):
        pra.libroom.fractional_delay(
            np.asfortranarray(np.zeros((4, fdl), dtype=np.float64)),
            d_edge,
            lut_gran,
            1,
        )
    with pytest.raises(RuntimeError):
        pra.libroom.fractional_delay(
            np.zeros((4, fdl), dtype=np.float64),
            np.zeros((4, 2), dtype=np.float64),
            lut_gran,
            1,
        )

    # Multi-threaded delay_sum parity vs single-threaded + validation
    rng = np.random.default_rng(19)
    n_irs, n_taps = 4000, 32
    irs = rng.standard_normal((n_irs, n_taps)).astype(np.float64)
    delays = rng.integers(0, 5000, size=n_irs, dtype=np.int32)
    out_1t = np.zeros(5000 + n_taps, dtype=np.float64)
    out_4t = np.zeros(5000 + n_taps, dtype=np.float64)
    pra.libroom.delay_sum(irs, delays, out_1t, 1)
    pra.libroom.delay_sum(irs, delays, out_4t, 4)
    assert np.allclose(out_1t, out_4t, atol=1e-11, rtol=1e-11)

    with pytest.raises(RuntimeError):
        pra.libroom.delay_sum(irs, delays, out_1t[::2], 1)  # non-contiguous output
    with pytest.raises(RuntimeError):
        pra.libroom.delay_sum(irs, delays, np.zeros(5000 + n_taps, dtype=np.int32), 1)


def test_interp_hist_matches_scipy_interp1d_and_edge_cases():
    """Vectorized uniform-grid interp_hist matches scipy.interp1d and handles edge cases."""
    rng = np.random.default_rng(3)
    hist = rng.uniform(0.0, 1.0, size=(7, 120))
    N = 120 * 64
    got = interp_hist(hist, N)

    pad = 32
    t = np.linspace(pad, N - 1 - pad, hist.shape[-1])
    f = interp1d(t, hist, axis=-1)
    ref = np.zeros_like(got)
    ref[..., pad:-pad] = f(np.arange(pad, N - pad))
    ref[..., :pad] = ref[..., [pad]]
    ref[..., -pad:] = ref[..., [-pad - 1]]
    assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)

    # Edge cases: N=0, n_input=1 (float64 output), pad=0 (N == n_input), 1D input
    empty = interp_hist(hist, 0)
    assert empty.shape == (7, 0) and empty.dtype == np.float64

    single = interp_hist(np.array([[2.5]], dtype=np.float32), 16)
    assert single.shape == (1, 16) and single.dtype == np.float64
    assert np.all(single == 2.5)

    same_len = interp_hist(np.array([1.0, 2.0, 3.0]), 3)
    assert np.allclose(same_len, [1.0, 2.0, 3.0])


def test_poisson_and_directional_sequence_omni_and_ir():
    """Vectorized poisson_sequence & directional_sequence work for omni and IR directivities."""
    pra.random.seed(99)
    volume = 10.0 * 7.5 * 3.5
    duration = 1.0
    c = 343.0
    max_rate = 10000
    t0, times = poisson_sequence(volume, duration, c, max_rate=max_rate)

    assert times[0] == t0
    assert times[-1] >= t0 + duration
    assert np.all(np.diff(times) >= 0)

    fs = 16000
    hist_bin_size = 0.004
    n_bins = int(np.ceil(duration / hist_bin_size))
    rng = np.random.default_rng(5)

    # 1-tap omni path
    hist_omni = np.ones((1, n_bins))
    resp_omni = np.ones((1, 1))
    seq_omni = directional_sequence(t0, times, resp_omni, hist_omni, hist_bin_size, fs)
    assert np.all(np.isfinite(seq_omni))
    assert np.max(np.abs(seq_omni)) > 0

    # Multi-tap directional IR path (uses libroom.delay_sum)
    n_dirs, n_taps = 12, 32
    hist_dir = rng.uniform(0.0, 1.0, size=(n_dirs, n_bins))
    resp_ir = rng.standard_normal((n_dirs, n_taps))
    seq_ir = directional_sequence(t0, times, resp_ir, hist_dir, hist_bin_size, fs)
    assert np.all(np.isfinite(seq_ir))
    assert seq_ir.shape[0] == int(times[-1] * fs) + n_taps + 1
    assert np.max(np.abs(seq_ir)) > 0


def test_shoebox_rt_slab_asymmetric_materials_and_corner_ray():
    """ShoeBox slab RT matches general Room with asymmetric per-wall materials and stops escaping corner rays."""
    lx, ly, lz = 4.0, 5.0, 3.0

    # Distinct absorption per wall so any wall-index mis-mapping fails loudly
    mats_3d = {
        "west": pra.Material(0.10, 0.0),
        "east": pra.Material(0.35, 0.0),
        "south": pra.Material(0.20, 0.0),
        "north": pra.Material(0.45, 0.0),
        "floor": pra.Material(0.15, 0.0),
        "ceiling": pra.Material(0.50, 0.0),
    }
    sb3 = pra.ShoeBox(
        [lx, ly, lz], fs=16000, max_order=1, materials=mats_3d, ray_tracing=True
    )
    sb3.add_source([1.1, 1.7, 1.3]).add_microphone([3.0, 3.5, 1.8])
    sb3.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    sb3.ray_tracing()

    corners2 = np.array([[0, lx, lx, 0], [0, 0, ly, ly]], dtype=float)
    # from_corners edge order: south (0->1), east (1->2), north (2->3), west (3->0)
    mats_2d_list = [
        mats_3d["south"],
        mats_3d["east"],
        mats_3d["north"],
        mats_3d["west"],
    ]
    gen3 = pra.Room.from_corners(
        corners2, fs=16000, materials=mats_2d_list, max_order=1, ray_tracing=True
    )
    gen3.extrude(
        lz, materials={"floor": mats_3d["floor"], "ceiling": mats_3d["ceiling"]}
    )
    gen3.add_source([1.1, 1.7, 1.3]).add_microphone([3.0, 3.5, 1.8])
    gen3.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    gen3.ray_tracing()

    h_sb = sb3.rt_histograms[0][0][0]
    h_gen = gen3.rt_histograms[0][0][0]
    n_min = min(h_sb.shape[-1], h_gen.shape[-1])
    assert np.allclose(h_sb[:, :n_min], h_gen[:, :n_min], rtol=1e-2, atol=1e-2)

    # 2D comparison with asymmetric per-wall materials
    mats_2d = {k: mats_3d[k] for k in ("west", "east", "south", "north")}
    sb2 = pra.ShoeBox(
        [lx, ly], fs=16000, max_order=1, materials=mats_2d, ray_tracing=True
    )
    sb2.add_source([1.1, 1.7]).add_microphone([3.0, 3.5])
    sb2.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    sb2.ray_tracing()

    gen2 = pra.Room.from_corners(
        corners2, fs=16000, materials=mats_2d_list, max_order=1, ray_tracing=True
    )
    gen2.add_source([1.1, 1.7]).add_microphone([3.0, 3.5])
    gen2.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    gen2.ray_tracing()

    h2_sb = sb2.rt_histograms[0][0][0]
    h2_gen = gen2.rt_histograms[0][0][0]
    n2_min = min(h2_sb.shape[-1], h2_gen.shape[-1])
    assert np.allclose(h2_sb[:, :n2_min], h2_gen[:, :n2_min], rtol=1e-2, atol=1e-2)

    # Degenerate corner-grazing ray starting within libroom_eps of north wall
    # pointing outward along +y must terminate (-1), NOT escape outside the box.
    hit_pt, wall_idx, _ = sb2.room_engine.next_wall_hit(
        [lx, ly - 5e-6], [lx - 0.6, ly - 5e-6 + 0.8], False
    )
    assert wall_idx == -1

    # Scattering ray tracing on ShoeBox (exercises RayScratch + is_shoebox fast path)
    sb_scat = pra.ShoeBox(
        [lx, ly, lz],
        fs=16000,
        max_order=1,
        materials=pra.Material("hard_surface", scattering=0.2),
        ray_tracing=True,
    )
    sb_scat.add_source([1.1, 1.7, 1.3]).add_microphone([3.0, 3.5, 1.8])
    sb_scat.set_ray_tracing(n_rays=1000, receiver_radius=0.5, time_thres=0.5)
    sb_scat.compute_rir()
    assert np.all(np.isfinite(sb_scat.rir[0][0]))
    assert np.max(np.abs(sb_scat.rir[0][0])) > 0


def test_image_source_shoebox_parity_2d_and_3d():
    """Rewritten zero-alloc image_source_shoebox matches general Room in 2D and 3D."""
    lx, ly, lz = 4.0, 5.0, 3.0
    mics_3d = np.array([[2.5, 1.1], [3.2, 1.7], [1.8, 1.3]])  # 2nd mic == source!
    src_3d = [1.1, 1.7, 1.3]
    mats = pra.Material("hard_surface")

    for max_order in (0, 3):
        sb = pra.ShoeBox([lx, ly, lz], fs=16000, max_order=max_order, materials=mats)
        sb.add_source(src_3d).add_microphone_array(mics_3d)
        sb.image_source_model()

        corners2 = np.array([[0, lx, lx, 0], [0, 0, ly, ly]], dtype=float)
        gen = pra.Room.from_corners(
            corners2, fs=16000, materials=mats, max_order=max_order
        )
        gen.extrude(lz, materials=mats)
        gen.add_source(src_3d).add_microphone_array(mics_3d)
        gen.image_source_model()

        # General DFS ISM can generate multiple reflection paths to the same
        # image location, with visibility selecting the unique visible one per mic.
        vis0 = gen.visibility[0][0].astype(bool)
        gen_imgs = gen.sources[0].images[:, vis0]
        gen_damp = gen.sources[0].damping[:, vis0]
        gen_ords = gen.sources[0].orders[vis0]
        gen_dirs0 = gen.sources[0].directions[0, :, vis0].T  # (3, N)

        assert sb.sources[0].images.shape == gen_imgs.shape
        assert np.all(np.isfinite(sb.sources[0].directions))

        # Sort images lexicographically to compare order-independently
        def _sort_key(imgs):
            return np.lexsort((imgs[2], imgs[1], imgs[0]))

        ks = _sort_key(sb.sources[0].images)
        kg = _sort_key(gen_imgs)
        assert np.allclose(sb.sources[0].images[:, ks], gen_imgs[:, kg], atol=1e-4)
        assert np.allclose(sb.sources[0].damping[:, ks], gen_damp[:, kg], atol=1e-4)
        assert np.array_equal(sb.sources[0].orders[ks], gen_ords[kg])
        assert np.allclose(
            sb.sources[0].directions[0, :, ks].T, gen_dirs0[:, kg], atol=1e-4
        )

    # 2D ShoeBox ISM parity
    sb2 = pra.ShoeBox([lx, ly], fs=16000, max_order=3, materials=pra.Material(0.2))
    sb2.add_source([1.1, 1.7]).add_microphone([2.5, 3.2])
    sb2.compute_rir()

    gen2 = pra.Room.from_corners(
        np.array([[0, lx, lx, 0], [0, 0, ly, ly]], dtype=float),
        fs=16000,
        materials=pra.Material(0.2),
        max_order=3,
    )
    gen2.add_source([1.1, 1.7]).add_microphone([2.5, 3.2])
    gen2.compute_rir()

    n_min = min(len(sb2.rir[0][0]), len(gen2.rir[0][0]))
    assert np.allclose(sb2.rir[0][0][:n_min], gen2.rir[0][0][:n_min], atol=1e-4)


def test_simulate_batched_fft_matches_fftconvolve_and_dtypes():
    """Batched FFT convolution in Room.simulate matches per-pair fftconvolve across dtypes."""
    rng = np.random.default_rng(42)
    fs = 16000
    sig1 = rng.standard_normal(4000).astype(np.float64)
    sig2 = rng.standard_normal(3200).astype(np.float64)

    room = pra.ShoeBox(
        [6.0, 5.0, 3.0],
        fs=fs,
        max_order=6,
        materials=pra.Material("hard_surface"),
        air_absorption=True,
    )
    room.add_source([1.5, 2.0, 1.5], signal=sig1, delay=0.0)
    room.add_source([4.5, 3.0, 1.8], signal=sig2, delay=0.025)
    room.add_microphone_array(
        np.array([[3.0, 3.2, 3.4], [2.5, 2.5, 2.5], [1.5, 1.5, 1.5]])
    )
    premix = room.simulate(return_premix=True)

    S, M, _ = premix.shape
    ref = np.zeros_like(premix)
    for m in range(M):
        for s in range(S):
            sig = room.sources[s].signal
            d = int(np.floor(room.sources[s].delay * fs))
            h = room.rir[m][s]
            ref[s, m, d : d + len(sig) + len(h) - 1] += fftconvolve(h, sig)

    assert np.allclose(premix, ref, atol=1e-11, rtol=1e-11)

    # Also verify float32, int16, and Python list signals with M=1
    for sig_in in [
        sig1.astype(np.float32),
        (sig1 * 1000).astype(np.int16),
        sig1[:500].tolist(),
    ]:
        r = pra.ShoeBox(
            [4.0, 4.0, 3.0], fs=fs, max_order=2, materials=pra.Material(0.2)
        )
        r.add_source([1.0, 1.0, 1.5], signal=sig_in).add_microphone([2.5, 2.5, 1.5])
        pm = r.simulate(return_premix=True)
        expected = fftconvolve(r.rir[0][0], np.asarray(sig_in))
        assert np.allclose(pm[0, 0, : len(expected)], expected, atol=1e-3, rtol=1e-4)
