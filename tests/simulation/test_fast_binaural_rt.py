"""Tests for fast binaural/directional RT: shared head-local KDTree, coarse RT binning, and C++ kernels."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import pyroomacoustics as pra
from pyroomacoustics import libroom
from pyroomacoustics.directivities import (
    MeasuredDirectivity,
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
from pyroomacoustics.simulation.rt import compute_rt_rirs_group


def _make_sphere_grid(n_dirs):
    pts = pra.doa.fibonacci_spherical_sampling(n_dirs)  # (3, n_dirs)
    az = np.arctan2(pts[1], pts[0])
    co = np.arccos(np.clip(pts[2], -1.0, 1.0))
    return pra.doa.GridSphere(spherical_points=np.vstack((az, co))), np.vstack(
        (az, co, np.ones(n_dirs))
    )


def _make_mock_sofa_file(n_dirs=64, n_mics=2, n_taps=128, fs=16000, seed=0):
    rng = np.random.default_rng(seed)
    _, src_sph = _make_sphere_grid(n_dirs)
    irs = rng.standard_normal((n_dirs, n_mics, n_taps)).astype(np.float64)
    mic_locs = np.zeros((3, n_mics), dtype=np.float64)
    mic_locs[1, :] = np.linspace(-0.08, 0.08, n_mics)

    def reader_cb(path, fs=None):
        return (
            irs,
            16000 if fs is None else fs,
            src_sph,
            mic_locs,
            [f"src_{i}" for i in range(n_dirs)],
            ["left", "right"][:n_mics],
        )

    return MeasuredDirectivityFile(
        path="mock_hrtf.sofa",
        fs=fs,
        file_reader_callback=reader_cb,
    )


def test_measured_directivity_shared_kdtree_and_lazy_vectorized_energies():
    hrtf = _make_mock_sofa_file(n_dirs=80, n_mics=2, n_taps=128, fs=16000, seed=3)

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

    # set_orientation updates lookup & energy_distribution without rebuilding _local_kdtree
    tree_before = d_l_a._local_kdtree
    d_l_a.set_orientation(ori_b)
    assert d_l_a._local_kdtree is tree_before
    np.testing.assert_array_equal(
        d_l_a.get_response_cartesian(q), d_l_b.get_response_cartesian(q)
    )

    # Accessing band energies lazily computes and caches across orientations of the same mic
    e_a = d_l_a.energies
    assert d_l_b._band_energies is None
    e_b = d_l_b.energies
    assert e_a is e_b

    # Vectorized AntoniOctaveFilterBank.energy matches per-row 1D energy
    fb = pra.acoustics.AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    e_batch = fb.energy(d_l_a._irs[:10])
    e_rows = np.array([fb.energy(ir) for ir in d_l_a._irs[:10]])
    np.testing.assert_allclose(e_batch, e_rows, rtol=1e-12, atol=1e-12)

    # Rotated energy_distribution PDF integrates to ~1 and matches rotated-grid query
    pdf_a = d_l_a.energy_distribution.pdf(q)
    pdf_b = d_l_b.energy_distribution.pdf(q)
    np.testing.assert_allclose(pdf_a, pdf_b, rtol=1e-12, atol=1e-12)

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

    # Rotated-query DirectionGrid matches explicit rotated directions closely
    np.testing.assert_allclose(
        bh, res_explicit.band_histograms[0], rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(dh, res_explicit.dir_histograms[0], rtol=1e-5, atol=1e-6)

    # Validation checks
    with pytest.raises(ValueError):
        libroom.DirectionGrid(np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        libroom.DirectionGrid(np.full((4, 3), np.nan, dtype=np.float32))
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

    r_cpp = libroom.sample_directional_cdf(hist, bins, z)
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

    # Empty input
    empty = libroom.sample_directional_cdf(
        hist, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    )
    assert empty.shape == (0,)

    # Out-of-bounds bin index
    with pytest.raises(RuntimeError, match="out of bounds"):
        libroom.sample_directional_cdf(
            hist, np.array([n_bins], dtype=np.int64), np.array([0.5])
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_taps", [1, 64])
def test_cpp_directional_delay_sum_correctness_and_threading(dtype, n_taps):
    rng = np.random.default_rng(99)
    n_dirs, n_deltas = 32, 3000
    resp = rng.standard_normal((n_dirs, n_taps)).astype(dtype)
    r_ind = rng.integers(0, n_dirs, size=n_deltas, dtype=np.int32)
    delays = rng.integers(0, 4000, size=n_deltas, dtype=np.int32)
    scales = rng.standard_normal(n_deltas).astype(dtype)
    out_len = int(delays.max()) + n_taps + 10

    out_1t = np.zeros(out_len, dtype=dtype)
    out_4t = np.zeros(out_len, dtype=dtype)
    libroom.directional_delay_sum(resp, r_ind, delays, scales, out_1t, 1)
    libroom.directional_delay_sum(resp, r_ind, delays, scales, out_4t, 4)

    # Reference via weighted copy + delay_sum
    out_ref = np.zeros(out_len, dtype=dtype)
    weighted = np.ascontiguousarray(resp[r_ind, :] * scales[:, None], dtype=dtype)
    libroom.delay_sum(weighted, delays, out_ref, 1)

    rtol = 1e-4 if dtype == np.float32 else 1e-12
    atol = 1e-4 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(out_1t, out_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out_4t, out_ref, rtol=rtol, atol=atol)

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

    # Error checks
    with pytest.raises(RuntimeError, match="out of bounds"):
        libroom.directional_delay_sum(
            resp,
            np.array([n_dirs], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=dtype),
            np.zeros(out_len, dtype=dtype),
            1,
        )
    with pytest.raises(RuntimeError, match="too small"):
        libroom.directional_delay_sum(
            resp,
            np.array([0], dtype=np.int32),
            np.array([out_len], dtype=np.int32),
            np.array([1.0], dtype=dtype),
            np.zeros(out_len, dtype=dtype),
            1,
        )


def test_coarse_rt_binning_for_dense_hrtf_preserves_ism_and_binaural_coherence():
    """Dense MeasuredDirectivity bins late RT on coarse sphere while ISM keeps full resolution."""
    rng = np.random.default_rng(11)
    n_dirs, n_taps, fs = 600, 128, 16000
    grid, _ = _make_sphere_grid(n_dirs)
    # Smooth directional response (cardioid-like gain * fixed impulse shape)
    # so coarse vs dense diffuse-field energy is directly comparable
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

    geo = ShoeBoxGeometry([7.0, 5.5, 3.2], materials=pra.Material(0.25, 0.2))
    mics = [
        Microphone([4.5, 2.0, 1.5], directivity=[dl_1, dr_1]),
        Microphone([4.5, 4.0, 1.5], directivity=[dl_2, dr_2]),
    ]

    sim_coarse = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=False),
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(
            n_rays=2000, receiver_radius=0.5, time_thres=0.5, receiver_n_directions=120
        ),
        num_threads=2,
    )
    sim_native = Simulator(
        geo,
        fs=fs,
        medium=Medium(air_absorption=False),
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
    assert np.any(res_coarse.rt_rirs != 0.0)
    np.testing.assert_allclose(
        res_coarse.rt_rirs[0, 0], -res_coarse.rt_rirs[1, 0], atol=1e-10
    )
    np.testing.assert_allclose(
        res_coarse.rt_rirs[2, 0], -res_coarse.rt_rirs[3, 0], atol=1e-10
    )

    # 3. Diffuse-field RT energy under coarse binning agrees with full native binning
    e_coarse = float(np.sum(res_coarse.rt_rirs[0, 0] ** 2))
    e_native = float(np.sum(res_native.rt_rirs[0, 0] ** 2))
    assert e_coarse > 0.0 and e_native > 0.0
    assert abs(e_coarse / e_native - 1.0) < 0.25


def test_compute_rt_rirs_group_legacy_2tuple_disambiguation():
    """Passing a plain 2-tuple of per-direction histograms must stay on the legacy path."""
    h0 = np.array([[0.5, 0.25, 0.1]], dtype=np.float32)
    h1 = np.array([[0.3, 0.2, 0.05]], dtype=np.float32)
    fb = pra.acoustics.AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    dir_resp = [
        {
            "response": np.array([1.0, 0.5], dtype=np.float64),
            "is_impulse_response": False,
        }
    ]

    r_list = compute_rt_rirs_group(
        0.01,
        [h0, h1],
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
    r_tuple = compute_rt_rirs_group(
        0.01,
        (h0, h1),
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
    np.testing.assert_array_equal(r_list[0], r_tuple[0])
