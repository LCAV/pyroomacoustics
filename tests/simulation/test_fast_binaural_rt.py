"""Tests for fast binaural/directional RT: shared head-local KDTree, coarse RT binning, and C++ kernels."""

import concurrent.futures
import copy
import pickle

import matplotlib
import numpy as np
import pytest
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pyroomacoustics as pra
from pyroomacoustics import libroom
from pyroomacoustics.directivities import (
    MeasuredDirectivity,
    MeasuredDirectivityEnergyDistribution,
    MeasuredDirectivityFile,
    Rotation3D,
)
from pyroomacoustics.simulation import (
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    ShoeBoxGeometry,
    Simulator,
)
from pyroomacoustics.simulation.rt import MarginalRTHistogram, compute_rt_rirs_group


def _make_sphere_grid(n_dirs):
    pts = pra.doa.fibonacci_spherical_sampling(n_dirs)  # (3, n_dirs)
    az = np.arctan2(pts[1], pts[0])
    co = np.arccos(np.clip(pts[2], -1.0, 1.0))
    return pra.doa.GridSphere(spherical_points=np.vstack((az, co))), np.vstack(
        (az, co, np.ones(n_dirs))
    )


def _make_mock_sofa_file(
    n_dirs=64, n_mics=2, n_taps=128, fs=16000, seed=0, interp_order=None
):
    rng = np.random.default_rng(seed)
    _, src_sph = _make_sphere_grid(n_dirs)
    irs = rng.standard_normal((n_dirs, n_mics, n_taps)).astype(np.float64)
    mic_grid, _ = _make_sphere_grid(max(n_mics, 4))
    mic_locs = mic_grid.cartesian[:, :n_mics].copy()

    def reader_cb(path, fs=None):
        return (
            irs,
            16000 if fs is None else fs,
            src_sph,
            mic_locs,
            [f"src_{i}" for i in range(n_dirs)],
            (
                ["left", "right"] + [f"mic_{i}" for i in range(2, n_mics)]
                if n_mics >= 2
                else ["left"]
            ),
        )

    return MeasuredDirectivityFile(
        path="mock_hrtf.sofa",
        fs=fs,
        interp_order=interp_order,
        interp_n_points=48,
        file_reader_callback=reader_cb,
    )


def test_measured_directivity_shared_kdtree_and_lazy_vectorized_energies():
    hrtf = _make_mock_sofa_file(n_dirs=80, n_mics=4, n_taps=128, fs=16000, seed=3)

    ori_a = Rotation3D([25.0, 40.0, -15.0], "zyx", degrees=True)
    ori_b = Rotation3D([-60.0, 110.0, 30.0], "zyx", degrees=True)

    d_l_a = hrtf.get_mic_directivity("left", orientation=ori_a)
    d_r_a = hrtf.get_mic_directivity("right", orientation=ori_a)
    d_l_b = hrtf.get_mic_directivity("left", orientation=ori_b)

    # All orientations & ears from the same MeasuredDirectivityFile share one head-local KDTree
    assert d_l_a._local_kdtree is d_r_a._local_kdtree
    assert d_l_a._local_kdtree is d_l_b._local_kdtree
    assert d_l_a._areas_cache is d_r_a._areas_cache

    # Band energies are lazy (not computed on construction for microphones)
    assert d_l_a._band_energies is None
    assert d_l_b._band_energies is None

    # Query rotation matches naive rotated KDTree bit-for-bit (both 2D and 1D queries)
    rng = np.random.default_rng(7)
    q = rng.standard_normal((50, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for d, ori in ((d_l_a, ori_a), (d_l_b, ori_b)):
        rot_pts = ori.rotate(d._original_grid.cartesian).T
        naive_tree = cKDTree(rot_pts)
        _, naive_idx = naive_tree.query(q)
        np.testing.assert_array_equal(d.get_response_cartesian(q), d._irs[naive_idx])
        np.testing.assert_array_equal(
            d.get_response_cartesian(q[0]), d._irs[naive_idx[0]]
        )
        np.testing.assert_allclose(d.get_direction_vectors(), rot_pts, atol=1e-14)

    # Non-tautological check: rotated energy_distribution PDF matches an independent
    # naive rotated-KDTree distribution AND integrates to ~1 over the sphere
    rot_pts_a = ori_a.rotate(d_l_a._original_grid.cartesian).T
    naive_dist_a = MeasuredDirectivityEnergyDistribution(
        cKDTree(rot_pts_a), d_l_a.energy_per_direction, areas=d_l_a.areas
    )
    np.testing.assert_allclose(
        d_l_a.energy_distribution.pdf(q), naive_dist_a.pdf(q), rtol=1e-12, atol=1e-12
    )
    integral_a = pra.directivities.spherical_integral(
        lambda x: d_l_a.energy_distribution.pdf(x.T), 500
    )
    assert abs(integral_a - 1.0) < 2e-2

    # Shared cached arrays are read-only so mutating one instance cannot corrupt others
    with pytest.raises(ValueError):
        d_l_a.energies[0, 0] = 0.0
    with pytest.raises(ValueError):
        d_l_a.areas[0] = 0.0

    # set_orientation updates lookup, energy_distribution, and sample_rays without rebuilding KDTree
    tree_before = d_l_a._local_kdtree
    d_l_a.set_orientation(ori_b)
    assert d_l_a._local_kdtree is tree_before
    rot_pts_b = ori_b.rotate(d_l_a._original_grid.cartesian).T
    naive_dist_b = MeasuredDirectivityEnergyDistribution(
        cKDTree(rot_pts_b), d_l_a.energy_per_direction, areas=d_l_a.areas
    )
    np.testing.assert_allclose(
        d_l_a.energy_distribution.pdf(q), naive_dist_b.pdf(q), rtol=1e-12, atol=1e-12
    )
    rays_b, en_b = d_l_a.sample_rays(200, rng=np.random.default_rng(11))
    assert rays_b.shape == (200, 3) and en_b.shape[0] == 200
    assert np.all(np.isfinite(en_b)) and np.all(en_b >= 0.0)

    # Accessing band energies shares cached result across orientations of the same mic
    e_a = d_l_a.energies
    assert d_l_b._band_energies is None
    e_b = d_l_b.energies
    assert e_a is e_b

    # Vectorized AntoniOctaveFilterBank.energy matches per-row 1D energy
    fb = pra.acoustics.AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    e_batch = fb.energy(d_l_a._irs[:10])
    e_rows = np.array([fb.energy(ir) for ir in d_l_a._irs[:10]])
    np.testing.assert_allclose(e_batch, e_rows, rtol=1e-12, atol=1e-12)

    # Constants change invalidates BOTH band energies and energy_distribution
    saved_base = pra.constants.get("octave_bands_base_freq")
    try:
        dist_before = d_l_a.energy_distribution
        n_bands_before = d_l_a.energies.shape[1]
        pra.constants.set("octave_bands_base_freq", 250.0)
        dist_after = d_l_a.energy_distribution
        n_bands_after = d_l_a.energies.shape[1]
        assert n_bands_after != n_bands_before
        assert dist_after is not dist_before
    finally:
        pra.constants.set("octave_bands_base_freq", saved_base)

    # get_source_directivity, interp_order shared grid, plot/plot_response, and pickle/deepcopy
    d_src_1 = hrtf.get_source_directivity("src_0", orientation=ori_a)
    d_src_2 = hrtf.get_source_directivity("src_1", orientation=ori_b)
    assert d_src_1._local_kdtree is d_src_2._local_kdtree

    hrtf_interp = _make_mock_sofa_file(
        n_dirs=32, n_mics=4, n_taps=64, fs=16000, seed=5, interp_order=2
    )
    di_l = hrtf_interp.get_mic_directivity("left", orientation=ori_a)
    di_r = hrtf_interp.get_mic_directivity("right", orientation=ori_b)
    assert di_l._local_kdtree is di_r._local_kdtree
    assert di_l.n_directions == 48

    ax1 = d_l_a.plot(freq_bin=2, n_grid=20)
    plt.close(ax1.figure)
    ax2 = d_l_a.plot_response(
        azimuth=np.linspace(0, 360, 19), colatitude=np.linspace(0, 180, 10)
    )
    plt.close(ax2.figure)

    d_unpickled = pickle.loads(pickle.dumps(d_l_a))
    d_copied = copy.deepcopy(d_l_a)
    np.testing.assert_array_equal(
        d_unpickled.get_response_cartesian(q), d_l_a.get_response_cartesian(q)
    )
    np.testing.assert_array_equal(
        d_copied.get_response_cartesian(q), d_l_a.get_response_cartesian(q)
    )

    # Mismatched mic_labels raises ValueError cleanly (no stray breakpoint)
    _, src_sph = _make_sphere_grid(16)
    with pytest.raises(ValueError, match="Number of labels"):
        MeasuredDirectivityFile(
            path="bad.sofa",
            fs=16000,
            mic_labels=["only_one"],
            file_reader_callback=lambda path, fs=None: (
                np.zeros((16, 2, 32)),
                16000,
                src_sph,
                np.zeros((3, 2)),
                None,
                ["l", "r"],
            ),
        )


def test_cpp_direction_grid_rotation_and_marginal_rt_histograms():
    mat = pra.Material(
        {
            "coeffs": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        },
        scattering=0.25,
    )
    geo = ShoeBoxGeometry([7.0, 5.5, 3.2], materials=mat)
    fb = pra.acoustics.AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    cpp_geo = geo.compile(octave_bands=fb)

    local_dirs = np.ascontiguousarray(
        pra.doa.fibonacci_spherical_sampling(64).T, dtype=np.float32
    )
    ori = Rotation3D([37.0, -52.0, 19.0], "zyx", degrees=True)
    rot_dirs = np.ascontiguousarray(
        local_dirs @ ori._rot_matrix.T.astype(np.float32), dtype=np.float32
    )
    inv_rot = np.ascontiguousarray(ori._rot_matrix.T, dtype=np.float32)

    grid = libroom.DirectionGrid(local_dirs)
    assert grid.n_dirs == 64

    mic_pos = np.array([5.0, 3.8, 1.6], dtype=np.float32)
    src_pos = np.array([1.5, 1.5, 1.5], dtype=np.float32)
    rt_params = libroom.RTParams(
        sound_speed=343.0,
        energy_thres=1e-7,
        time_thres=0.5,
        receiver_radius=0.5,
        hist_bin_size=0.004,
        is_hybrid_sim=False,
        ism_order=0,
    )

    # Shared DirectionGrid + inv_rotation matches explicit rotated directions
    res_shared_1t = cpp_geo.ray_tracing(
        src_pos, [libroom.MicSpec3D(mic_pos, grid, inv_rot)], 2000, rt_params, 1, 77
    )
    res_shared_4t = cpp_geo.ray_tracing(
        src_pos, [libroom.MicSpec3D(mic_pos, grid, inv_rot)], 2000, rt_params, 4, 77
    )
    res_explicit = cpp_geo.ray_tracing(
        src_pos, [libroom.MicSpec3D(mic_pos, rot_dirs)], 2000, rt_params, 1, 77
    )

    # Strict multi-thread bit-for-bit determinism
    np.testing.assert_array_equal(
        res_shared_1t.band_histograms[0], res_shared_4t.band_histograms[0]
    )
    np.testing.assert_array_equal(
        res_shared_1t.dir_histograms[0], res_shared_4t.dir_histograms[0]
    )

    # Marginal invariants: sum_b band_hist == sum_d dir_hist per time bin
    bh = res_shared_1t.band_histograms[0]
    dh = res_shared_1t.dir_histograms[0]
    assert bh.shape[0] == 7 and dh.shape[0] == 64 and bh.shape[1] == dh.shape[1]
    assert bh.shape[1] > 0
    np.testing.assert_allclose(bh.sum(axis=0), dh.sum(axis=0), rtol=1e-5, atol=1e-7)

    # Multi-band omnidirectional mic: dir_histograms has shape (1, n_bins) == band_hist.sum(axis=0)
    res_omni = cpp_geo.ray_tracing(
        src_pos, [libroom.MicSpec3D(mic_pos)], 1000, rt_params, 2, 77
    )
    bh_o = res_omni.band_histograms[0]
    dh_o = res_omni.dir_histograms[0]
    assert bh_o.shape[0] == 7 and dh_o.shape == (1, bh_o.shape[1])
    np.testing.assert_allclose(bh_o.sum(axis=0), dh_o[0], rtol=1e-6, atol=1e-8)

    # Rotated-query DirectionGrid matches explicit rotated directions:
    # band histograms and per-time-bin totals match to float32 precision, while a rare
    # ray landing within ~1e-7 of a Voronoi bisector can flip between adjacent bins
    # across compilers/FMA modes (e.g. MSVC vs Clang).
    dh_exp = res_explicit.dir_histograms[0]
    np.testing.assert_allclose(
        bh, res_explicit.band_histograms[0], rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(dh.sum(axis=0), dh_exp.sum(axis=0), rtol=1e-6, atol=1e-8)
    close_mask = np.isclose(dh, dh_exp, rtol=1e-5, atol=1e-6)
    assert np.mean(close_mask) > 0.99
    rel_l1 = float(np.sum(np.abs(dh - dh_exp)) / np.sum(dh_exp))
    assert rel_l1 < 1e-2

    # Sanity check: unrotated grid does NOT match the rotated directional histogram
    res_unrot = cpp_geo.ray_tracing(
        src_pos, [libroom.MicSpec3D(mic_pos, grid)], 2000, rt_params, 1, 77
    )
    dh_unrot = res_unrot.dir_histograms[0]
    assert float(np.sum(np.abs(dh_unrot - dh_exp)) / np.sum(dh_exp)) > 0.5

    # Validation checks (including 1-row NaN in DirectionGrid)
    with pytest.raises(ValueError):
        libroom.DirectionGrid(np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        libroom.DirectionGrid(np.full((4, 3), np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        libroom.DirectionGrid(np.array([[np.nan, 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        libroom.MicSpec3D(mic_pos, grid, np.full((3, 3), np.inf, dtype=np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("unsorted", [False, True])
def test_cpp_sample_directional_cdf_matches_reference(dtype, unsorted):
    rng = np.random.default_rng(123)
    n_dirs, n_bins = 48, 20
    hist = rng.uniform(0.0, 1.0, size=(n_dirs, n_bins)).astype(dtype)
    hist[:, 2] = 0.0  # empty bin -> uniform fallback
    hist[5:12, :] = 0.0  # interior zero plateau -> must never be sampled
    if dtype == np.float32:
        hist = np.asfortranarray(hist)

    bins = np.sort(rng.integers(0, n_bins, size=500, dtype=np.int64))
    if unsorted:
        rng.shuffle(bins)
    z = rng.uniform(0.0, 1.0, size=500)
    z[0] = 0.0
    z[-1] = 1.0

    r_cpp = libroom.sample_directional_cdf(hist=hist, bins=bins, z=z)
    assert r_cpp.dtype == np.int32
    assert not np.any((r_cpp >= 5) & (r_cpp < 12) & (bins != 2))

    # Brute-force reference in float64
    h64 = hist.astype(np.float64)
    cumul = np.cumsum(h64, axis=0)
    unif = np.cumsum(np.ones((n_dirs, 1)), axis=0)
    mask = cumul[[-1], :] > 1e-10
    denom = np.where(mask, cumul[[-1], :], unif[[-1], :])
    cdf = np.where(mask, cumul, unif) / denom
    r_ref = np.minimum(np.sum(z[None, :] > cdf[:, bins], axis=0), n_dirs - 1).astype(
        np.int32
    )
    np.testing.assert_array_equal(r_cpp, r_ref)


def test_cpp_sample_directional_cdf_edge_cases_and_validation():
    # Empty deltas, n_dirs == 1, n_bins == 1, C-order float32, strided slice
    hist_c32 = np.ones((8, 4), dtype=np.float32)
    assert libroom.sample_directional_cdf(
        hist_c32, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    ).shape == (0,)
    r_1dir = libroom.sample_directional_cdf(
        np.ones((1, 1), dtype=np.float64),
        np.array([0, 0], dtype=np.int64),
        np.array([0.0, 0.99]),
    )
    np.testing.assert_array_equal(r_1dir, np.array([0, 0], dtype=np.int32))
    r_strided = libroom.sample_directional_cdf(
        hist_c32[::2, ::2],
        np.array([1, 0], dtype=np.int64),
        np.array([0.25, 0.75]),
    )
    assert r_strided.shape == (2,) and np.all((r_strided >= 0) & (r_strided < 4))

    # Unsorted lookup into a wide histogram uses O(n_dirs + n_deltas) memory cleanly
    wide_hist = np.ones((16, 10000), dtype=np.float32, order="F")
    r_wide = libroom.sample_directional_cdf(
        wide_hist,
        np.array([9999, 0], dtype=np.int64),
        np.array([0.5, 0.5]),
    )
    assert r_wide.shape == (2,)

    # Validation errors: negative/OOB bins, negative/NaN/Inf hist, NaN z, zero dims, length mismatch
    with pytest.raises(RuntimeError, match="out of bounds"):
        libroom.sample_directional_cdf(
            hist_c32, np.array([-1], dtype=np.int64), np.array([0.5])
        )
    with pytest.raises(RuntimeError, match="out of bounds"):
        libroom.sample_directional_cdf(
            hist_c32, np.array([4], dtype=np.int64), np.array([0.5])
        )
    with pytest.raises(RuntimeError, match="finite"):
        libroom.sample_directional_cdf(
            hist_c32, np.array([0], dtype=np.int64), np.array([np.nan])
        )
    for bad_val in (-0.1, np.nan, np.inf):
        bad_h = np.ones((4, 2), dtype=np.float64)
        bad_h[1, 0] = bad_val
        with pytest.raises(RuntimeError):
            libroom.sample_directional_cdf(
                bad_h, np.array([0], dtype=np.int64), np.array([0.5])
            )
    with pytest.raises(RuntimeError):
        libroom.sample_directional_cdf(
            np.zeros((0, 2), dtype=np.float64),
            np.array([0], dtype=np.int64),
            np.array([0.5]),
        )
    with pytest.raises(RuntimeError):
        libroom.sample_directional_cdf(
            hist_c32, np.array([0, 1], dtype=np.int64), np.array([0.5])
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_taps", [1, 64])
def test_cpp_directional_delay_sum_correctness_and_threading(dtype, n_taps):
    rng = np.random.default_rng(99)
    # 6000 * 64 = 384000 taps -> triggers all 4 workers (threshold 65536 taps/worker)
    n_dirs, n_deltas = 32, 6000
    resp = rng.standard_normal((n_dirs, n_taps)).astype(dtype)
    r_ind = rng.integers(0, n_dirs, size=n_deltas, dtype=np.int32)
    delays = rng.integers(0, 4000, size=n_deltas, dtype=np.int32)
    scales = rng.standard_normal(n_deltas).astype(dtype)
    out_len = int(delays.max()) + n_taps + 10

    # Verify accumulation onto a non-zero initial buffer as well
    init = rng.standard_normal(out_len).astype(dtype)
    out_1t = init.copy()
    out_4t = init.copy()
    out_0t = init.copy()
    libroom.directional_delay_sum(
        response=resp,
        dir_indices=r_ind,
        delays=delays,
        scales=scales,
        output=out_1t,
        num_threads=1,
    )
    libroom.directional_delay_sum(resp, r_ind, delays, scales, out_4t, 4)
    libroom.directional_delay_sum(resp, r_ind, delays, scales, out_0t, 0)

    # Reference via weighted copy + delay_sum
    out_ref = init.copy()
    weighted = np.ascontiguousarray(resp[r_ind, :] * scales[:, None], dtype=dtype)
    libroom.delay_sum(weighted, delays, out_ref, 1)

    rtol = 1e-4 if dtype == np.float32 else 1e-12
    atol = 1e-4 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(out_1t, out_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out_4t, out_ref, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(out_0t, out_1t)

    # Omni fast path (empty dir_indices -> constant row 0)
    out_omni = np.zeros(out_len, dtype=dtype)
    libroom.directional_delay_sum(
        resp[:1], np.empty(0, dtype=np.int32), delays, scales, out_omni, 2
    )
    out_omni_ref = np.zeros(out_len, dtype=dtype)
    libroom.directional_delay_sum(
        resp[:1], np.zeros(n_deltas, dtype=np.int32), delays, scales, out_omni_ref, 2
    )
    np.testing.assert_array_equal(out_omni, out_omni_ref)


def test_cpp_directional_delay_sum_edge_cases_and_validation():
    resp = np.ones((4, 8), dtype=np.float64)
    out = np.zeros(32, dtype=np.float64)

    # n_deltas == 0 is a clean no-op
    libroom.directional_delay_sum(
        resp,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
        out,
        1,
    )
    assert np.all(out == 0.0)

    # n_taps == 0 still validates invalid delays / dir_indices
    with pytest.raises(RuntimeError, match="non-negative"):
        libroom.directional_delay_sum(
            np.zeros((4, 0), dtype=np.float64),
            np.array([0], dtype=np.int32),
            np.array([-1], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            out,
            1,
        )
    with pytest.raises(RuntimeError, match="out of bounds"):
        libroom.directional_delay_sum(
            resp,
            np.array([-1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            out,
            1,
        )
    with pytest.raises(RuntimeError, match="out of bounds"):
        libroom.directional_delay_sum(
            resp,
            np.array([4], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            out,
            1,
        )
    with pytest.raises(RuntimeError, match="at least one direction"):
        libroom.directional_delay_sum(
            np.zeros((0, 8), dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            out,
            1,
        )
    with pytest.raises(RuntimeError, match="too small"):
        libroom.directional_delay_sum(
            resp,
            np.array([0], dtype=np.int32),
            np.array([30], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            out,
            1,
        )
    ro_out = np.zeros(32, dtype=np.float64)
    ro_out.setflags(write=False)
    with pytest.raises(RuntimeError, match="writeable"):
        libroom.directional_delay_sum(
            resp,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            ro_out,
            1,
        )


def test_coarse_rt_binning_multiband_air_abs_outside_and_concurrency():
    """Dense HRTF coarse RT preserves ISM, binaural coherence, multiband+air_abs, and thread safety."""
    rng = np.random.default_rng(11)
    n_dirs, n_taps, fs = 600, 128, 16000
    grid, _ = _make_sphere_grid(n_dirs)
    pts = grid.cartesian.T  # (n_dirs, 3)
    base_ir = rng.standard_normal(n_taps) * np.exp(-np.arange(n_taps) / 20.0)
    ir_l = (0.5 + 0.5 * pts[:, [1]]) * base_ir[None, :]
    ir_r = -ir_l  # exact negative for coherence assertion

    ori_1 = Rotation3D([0.0, 30.0], "yz", degrees=True)
    ori_2 = Rotation3D([0.0, 150.0], "yz", degrees=True)
    dl_1 = MeasuredDirectivity(ori_1, grid, ir_l, fs)
    dr_1 = MeasuredDirectivity(ori_1, grid, ir_r, fs, _local_kdtree=dl_1._local_kdtree)
    dl_2 = MeasuredDirectivity(ori_2, grid, ir_l, fs, _local_kdtree=dl_1._local_kdtree)
    dr_2 = MeasuredDirectivity(ori_2, grid, ir_r, fs, _local_kdtree=dl_1._local_kdtree)

    mat_mb = pra.Material(
        {
            "coeffs": [0.15, 0.18, 0.22, 0.25, 0.28, 0.32, 0.36],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        },
        scattering=0.2,
    )
    geo = ShoeBoxGeometry([7.0, 5.5, 3.2], materials=mat_mb)
    mics = [
        Microphone([4.5, 2.0, 1.5], directivity=[dl_1, dr_1]),
        Microphone([4.5, 4.0, 1.5], directivity=[dl_2, dr_2]),
        Microphone([12.0, 12.0, 1.5], directivity=[dl_1, dr_1]),  # outside room
    ]

    sim_coarse = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(
            n_rays=2000, receiver_radius=0.5, time_thres=0.5, receiver_n_directions=120
        ),
        num_threads=2,
    )
    sim_native = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(
            n_rays=2000, receiver_radius=0.5, time_thres=0.5, receiver_n_directions=1000
        ),
        num_threads=2,
    )

    res_coarse = sim_coarse.compute_rir(
        [1.5, 2.5, 1.5], mics, seed=42, return_components=True
    )
    res_native = sim_native.compute_rir(
        [1.5, 2.5, 1.5], mics, seed=42, return_components=True
    )

    # 1. Early ISM component uses full 600-direction resolution in both modes -> bit-for-bit equal
    np.testing.assert_array_equal(res_coarse.ism_rirs, res_native.ism_rirs)

    # 2. Opposite-sign binaural pairs share coarse RT draws -> exact negation in both heads
    assert np.any(res_coarse.rt_rirs[:4] != 0.0)
    np.testing.assert_allclose(
        res_coarse.rt_rirs[0, 0], -res_coarse.rt_rirs[1, 0], atol=1e-10
    )
    np.testing.assert_allclose(
        res_coarse.rt_rirs[2, 0], -res_coarse.rt_rirs[3, 0], atol=1e-10
    )
    # Outside-room directional mic stays identically zero
    assert np.all(res_coarse.rirs[4:, :, :] == 0.0)

    # 3. Diffuse-field RT energy under coarse binning agrees with full native binning
    e_coarse = float(np.sum(res_coarse.rt_rirs[0, 0] ** 2))
    e_native = float(np.sum(res_native.rt_rirs[0, 0] ** 2))
    assert e_coarse > 0.0 and e_native > 0.0
    assert abs(e_coarse / e_native - 1.0) < 0.25

    # 4. Concurrent compute_rir calls sharing MeasuredDirectivityFile match serial runs
    hrtf = _make_mock_sofa_file(n_dirs=48, n_mics=2, n_taps=128, fs=fs, seed=9)
    jobs = [
        (
            [1.5, 2.0 + 0.3 * i, 1.5],
            [
                Microphone(
                    [4.5, 2.5, 1.5],
                    directivity=[
                        hrtf.get_mic_directivity(
                            "left", Rotation3D([0.0, i * 45.0], "yz", degrees=True)
                        ),
                        hrtf.get_mic_directivity(
                            "right", Rotation3D([0.0, i * 45.0], "yz", degrees=True)
                        ),
                    ],
                )
            ],
            100 + i,
        )
        for i in range(4)
    ]
    serial = [sim_coarse.compute_rir(s, m, seed=sd) for s, m, sd in jobs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(
            pool.map(lambda j: sim_coarse.compute_rir(j[0], j[1], seed=j[2]), jobs)
        )
    for ref, par in zip(serial, parallel):
        np.testing.assert_array_equal(par.rirs, ref.rirs)


def test_rt_group_num_threads_zero_marginal_validation_and_2tuple_disambiguation():
    """Cover num_threads=0/None with multiband+air_abs, MarginalRTHistogram validation, and 2-tuple legacy."""
    fb = pra.acoustics.AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    n_bands = fb.n_bands
    bh = np.full((n_bands, 6), 0.2, dtype=np.float32, order="F")
    dh = np.full((4, 6), 0.05 * n_bands, dtype=np.float32, order="F")
    dir_resp = [
        {"response": np.ones(4, dtype=np.float64), "is_impulse_response": False}
    ]
    air_abs = np.full(n_bands, 1e-3, dtype=np.float64)

    # num_threads=0 and num_threads=1 must both succeed (never crash scipy.fft) and match
    r0 = compute_rt_rirs_group(
        0.01,
        MarginalRTHistogram(band_hist=bh, dir_hist=dh),
        dir_resp,
        0.004,
        64,
        100.0,
        81,
        343.0,
        16000,
        fb,
        air_abs_coeffs=air_abs,
        rng=np.random.default_rng(7),
        num_threads=0,
    )
    r1 = compute_rt_rirs_group(
        0.01,
        MarginalRTHistogram(band_hist=bh, dir_hist=dh),
        dir_resp,
        0.004,
        64,
        100.0,
        81,
        343.0,
        16000,
        fb,
        air_abs_coeffs=air_abs,
        rng=np.random.default_rng(7),
        num_threads=1,
    )
    np.testing.assert_array_equal(r0[0], r1[0])

    # Trailing zero columns in a caller-constructed MarginalRTHistogram are trimmed cleanly
    bh_pad = np.pad(bh, ((0, 0), (0, 4)))
    dh_pad = np.pad(dh, ((0, 0), (0, 4)))
    r_trim = compute_rt_rirs_group(
        0.01,
        MarginalRTHistogram(band_hist=bh_pad, dir_hist=dh_pad),
        dir_resp,
        0.004,
        64,
        100.0,
        81,
        343.0,
        16000,
        fb,
        air_abs_coeffs=air_abs,
        rng=np.random.default_rng(7),
        num_threads=1,
    )
    np.testing.assert_array_equal(r_trim[0], r1[0])

    # All-zero MarginalRTHistogram returns zero buffer of length fdl // 2
    r_zero = compute_rt_rirs_group(
        0.01,
        MarginalRTHistogram(
            band_hist=np.zeros((n_bands, 3), dtype=np.float32),
            dir_hist=np.zeros((4, 3), dtype=np.float32),
        ),
        dir_resp,
        0.004,
        64,
        100.0,
        81,
        343.0,
        16000,
        fb,
        rng=np.random.default_rng(7),
        num_threads=1,
    )
    np.testing.assert_array_equal(r_zero[0], np.zeros(40))

    # Mismatched time bins in MarginalRTHistogram raises ValueError
    with pytest.raises(ValueError, match="time bins"):
        compute_rt_rirs_group(
            0.01,
            MarginalRTHistogram(band_hist=bh, dir_hist=dh[:, :3]),
            dir_resp,
            0.004,
            64,
            100.0,
            81,
            343.0,
            16000,
            fb,
            rng=np.random.default_rng(7),
            num_threads=1,
        )

    # AntoniOctaveFilterBank.analysis / combine_bands guard workers=0
    sig = np.random.default_rng(0).standard_normal(256)
    a0 = fb.analysis(sig, workers=0)
    a1 = fb.analysis(sig, workers=1)
    np.testing.assert_array_equal(a0, a1)
    c0 = fb.combine_bands(a0.T, workers=0)
    c1 = fb.combine_bands(a0.T, workers=1)
    np.testing.assert_array_equal(c0, c1)

    # Legacy 2-tuple of per-direction histograms stays on the legacy path
    h0 = np.array([[0.5, 0.25, 0.1]], dtype=np.float32)
    h1 = np.array([[0.3, 0.2, 0.05]], dtype=np.float32)
    dir_resp_2 = [
        {
            "response": np.array([1.0, 0.5], dtype=np.float64),
            "is_impulse_response": False,
        }
    ]
    r_list = compute_rt_rirs_group(
        0.01,
        [h0, h1],
        dir_resp_2,
        0.004,
        64,
        100.0,
        81,
        343.0,
        16000,
        fb,
        rng=np.random.default_rng(7),
        num_threads=1,
    )
    r_tuple = compute_rt_rirs_group(
        0.01,
        (h0, h1),
        dir_resp_2,
        0.004,
        64,
        100.0,
        81,
        343.0,
        16000,
        fb,
        rng=np.random.default_rng(7),
        num_threads=1,
    )
    np.testing.assert_array_equal(r_list[0], r_tuple[0])


def test_directional_sequence_absolute_time_bins_and_collision_energy():
    """Verify directional CDF uses absolute time bins (not shifted by t0) and exact collision energy."""
    from pyroomacoustics.simulation.rt import directional_sequence, poisson_sequence

    # 1. Absolute time-bin alignment:
    #    hist is zero before t0 = 0.020 s (bins 0..4), 100% dir 0 in bin 5 ([0.020, 0.024)),
    #    and 100% dir 1 in bin 6 ([0.024, 0.028)).
    hist_bin_size = 0.004
    t0 = 0.020  # bin 5
    fs = 16000
    hist = np.zeros((3, 8), dtype=np.float64)
    hist[0, 5] = 1.0
    hist[1, 6] = 1.0
    hist[2, 7] = 1.0

    # Poison unused directions per bin with huge amplitude so any t0-shift is caught immediately
    times_bin5 = np.linspace(0.0201, 0.0239, 40)
    resp = np.array([[1.0], [1e4], [1e4]], dtype=np.float64)
    seq5 = directional_sequence(
        t0, times_bin5, resp, hist, hist_bin_size, fs, rng=np.random.default_rng(1)
    )
    assert np.any(seq5 != 0.0)
    assert np.max(np.abs(seq5)) < 10.0

    # Verify bin 6 selects dir 1 (response = 1.0) and never dir 0 or dir 2 (1e4)
    times_bin6 = np.linspace(0.0241, 0.0279, 40)
    resp6 = np.array([[1e4], [1.0], [1e4]], dtype=np.float64)
    seq6 = directional_sequence(
        t0, times_bin6, resp6, hist, hist_bin_size, fs, rng=np.random.default_rng(2)
    )
    assert np.any(seq6 != 0.0)
    assert np.max(np.abs(seq6)) < 10.0

    # 2. Collision-exact energy normalization at fs = 8000 Hz (lambda/fs = 10000/8000 = 1.25):
    #    Expected energy per histogram bin of an omni unit-response sequence must be ~1.0
    #    (previously ~1.75 / +2.43 dB due to binary_sequence overwriting colliding pulses).
    fs_low = 8000
    hbss = int(round(hist_bin_size * fs_low))  # 32 samples per 4 ms bin
    rng = np.random.default_rng(42)
    t_start, times = poisson_sequence(
        volume=50.0, duration=2.0, c=343.0, t0=0.05, rng=rng
    )
    seq = directional_sequence(
        t_start,
        times,
        np.ones((1, 1), dtype=np.float64),
        np.ones((1, 600), dtype=np.float64),
        hist_bin_size,
        fs_low,
        rng=rng,
    )
    # Measure average energy per bin in the saturated interior region [0.5 s, 1.8 s]
    i0 = int(0.5 * fs_low)
    i1 = int(1.8 * fs_low)
    n_interior_bins = (i1 - i0) // hbss
    seg = seq[i0 : i0 + n_interior_bins * hbss].reshape(n_interior_bins, hbss)
    mean_bin_energy = float(np.mean(np.sum(seg**2, axis=1)))
    assert abs(mean_bin_energy - 1.0) < 0.05
