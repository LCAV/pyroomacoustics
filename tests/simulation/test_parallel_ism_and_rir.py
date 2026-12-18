"""Tests for parallel general-mesh ISM, fast cached octave-band synthesis, and parallel Stage 3 RIR synthesis."""

import concurrent.futures
import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.acoustics import (
    AntoniOctaveFilterBank,
    OctaveBandsFactory,
    magnitude_response_to_minimum_phase,
)
from pyroomacoustics.directivities import (
    Cardioid,
    DirectionVector,
    MeasuredDirectivity,
    RealSphericalHarmonicsDirectivity,
    Rotation3D,
)
from pyroomacoustics.simulation import (
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    RIRConfig,
    RoomGeometry,
    ShoeBoxGeometry,
    Simulator,
    Source,
)
from pyroomacoustics.simulation.ism import compute_ism_rir, multi_convolve


def _make_nonconvex_room(n_sides=40, height=5.0, multiband=True):
    ang = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    r = 8.0 + 1.4 * np.cos(5.0 * ang)
    corners = np.column_stack([12.0 + r * np.cos(ang), 12.0 + r * np.sin(ang)])
    if multiband:
        mat = pra.Material(
            {
                "coeffs": [0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.35],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            },
            scattering=0.2,
        )
    else:
        mat = pra.Material(0.25, 0.2)
    return RoomGeometry.from_floorplan(corners, height=height, materials=mat)


@pytest.mark.parametrize("is_hybrid", [False, True])
def test_cpp_parallel_general_ism_bit_exact_determinism(is_hybrid):
    """Parallel C++ general-mesh ISM must match num_threads=1 bit-for-bit on every field."""
    geo = _make_nonconvex_room(n_sides=40, height=5.0, multiband=True)
    fb = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    cpp_geo = geo.compile(octave_bands=fb)
    assert not cpp_geo.is_convex

    src = np.array([10.5, 11.0, 1.8], dtype=np.float32)
    mics = np.array(
        [[8.5 + (i % 4) * 2.2, 9.0 + (i // 4) * 3.0, 1.5] for i in range(8)],
        dtype=np.float32,
    )

    ref = cpp_geo.image_source_model(src, mics, 2, is_hybrid, 1)
    assert ref.n_images > 10

    # Verify source_directions is cleanly zeroed for non-visible (mic, image) pairs
    vis = np.array(ref.visible_mics, dtype=bool)
    sdirs = (
        np.asarray(ref.source_directions, dtype=np.float32)
        .reshape((3, ref.n_images, len(mics)))
        .transpose(2, 0, 1)
    )
    assert np.any(~vis)
    assert np.all(sdirs[~vis[:, None, :].repeat(3, axis=1)] == 0.0)

    for nt in (0, 2, 4, 8):
        res = cpp_geo.image_source_model(src, mics, 2, is_hybrid, nt)
        assert res.n_images == ref.n_images
        np.testing.assert_array_equal(res.images, ref.images)
        np.testing.assert_array_equal(res.orders, ref.orders)
        np.testing.assert_array_equal(res.gen_walls, ref.gen_walls)
        np.testing.assert_array_equal(res.attenuations, ref.attenuations)
        np.testing.assert_array_equal(res.visible_mics, ref.visible_mics)
        np.testing.assert_array_equal(res.source_directions, ref.source_directions)
        np.testing.assert_array_equal(res.wall_seq_data, ref.wall_seq_data)
        np.testing.assert_array_equal(res.wall_seq_offsets, ref.wall_seq_offsets)

    # Edge cases: max_order=0, max_order=-1, empty mic array (early return)
    r0 = cpp_geo.image_source_model(src, mics, 0, is_hybrid, 4)
    assert r0.n_images == 1
    r_neg = cpp_geo.image_source_model(src, mics, -1, is_hybrid, 4)
    assert r_neg.n_images == 0
    r_empty = cpp_geo.image_source_model(
        src, np.zeros((0, 3), dtype=np.float32), 2, is_hybrid, 4
    )
    assert r_empty.n_images == 0


def test_cpp_parallel_general_ism_order3_blocked_direct_and_more_threads_than_walls():
    """Cover max_order=3 multi-level wall chains, occluded direct path, single-band, and nt > n_walls."""
    # L-shaped room (8 walls) where direct path around the inner corner is blocked
    l_corners = [
        [0.0, 0.0],
        [6.0, 0.0],
        [6.0, 2.5],
        [2.5, 2.5],
        [2.5, 6.0],
        [0.0, 6.0],
    ]
    geo_l = RoomGeometry.from_floorplan(
        l_corners, height=3.0, materials=pra.Material(0.2, 0.1)
    )
    cpp_l = geo_l.compile()  # single-band, 8 walls
    src = np.array([5.0, 1.0, 1.5], dtype=np.float32)
    # 4 mics around the corner -> direct path occluded, order=3 triggers parallel (4 * 8^3 = 2048)
    mics = np.array(
        [[1.0, 4.5, 1.5], [1.2, 5.0, 1.5], [1.5, 4.8, 1.5], [0.8, 5.2, 1.5]],
        dtype=np.float32,
    )
    ref = cpp_l.image_source_model(src, mics, 3, False, 1)
    assert ref.n_images > 0
    # Depth-0 direct path is occluded for all mics so no order-0 image is stored
    assert np.all(np.array(ref.orders) >= 1)

    # num_threads=16 > n_walls=8 clamps cleanly to n_walls workers
    par = cpp_l.image_source_model(src, mics, 3, False, 16)
    assert par.n_images == ref.n_images
    np.testing.assert_array_equal(par.images, ref.images)
    np.testing.assert_array_equal(par.orders, ref.orders)
    np.testing.assert_array_equal(par.gen_walls, ref.gen_walls)
    np.testing.assert_array_equal(par.attenuations, ref.attenuations)
    np.testing.assert_array_equal(par.visible_mics, ref.visible_mics)
    np.testing.assert_array_equal(par.source_directions, ref.source_directions)
    np.testing.assert_array_equal(par.wall_seq_data, ref.wall_seq_data)
    np.testing.assert_array_equal(par.wall_seq_offsets, ref.wall_seq_offsets)


@pytest.mark.parametrize("min_phase", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_octave_filterbank_cached_synthesis_matches_wavelet_reference(min_phase, dtype):
    """Cached basis-matrix synthesis must match direct wavelet_analysis/synthesis."""
    fb = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    rng = np.random.default_rng(17)

    for shape in ((fb.n_bands,), (12, fb.n_bands), (2, 4, fb.n_bands)):
        coeffs = rng.uniform(0.05, 1.0, size=shape).astype(dtype)
        # Include an all-zero band row to exercise min_phase precision on zeros
        if len(shape) >= 2:
            coeffs[..., 0, :] = 0.0
        out = fb.synthesis(coeffs, min_phase=min_phase)
        assert out.shape == shape[:-1] + (fb.n_fft,)
        assert out.dtype == dtype

        # Reference via explicit wavelet_analysis + wavelet_synthesis in float64
        ir_ref = np.zeros(shape[:-1] + (fb.n_fft,), dtype=np.float64)
        ir_ref[..., fb.n_fft // 2] = 1.0
        sig, params = fb.wavelet_analysis(ir_ref, oversampling=2)
        coeffs64 = coeffs.astype(np.float64)
        for b in range(fb.n_bands):
            sig[b] *= coeffs64[..., [b]]
        ir_ref = fb.wavelet_synthesis(sig, params).sum(axis=-1)
        if min_phase:
            mag = np.abs(np.fft.rfft(ir_ref, axis=-1))
            ir_ref = magnitude_response_to_minimum_phase(
                mag, ir_ref.shape[-1], axis=-1, eps=1e-7
            )

        tol = 1e-5 if dtype == np.float32 else 1e-12
        np.testing.assert_allclose(out, ir_ref, rtol=tol, atol=tol)


def test_octave_filterbank_synthesis_edge_cases_cold_concurrency_and_pickle():
    """Cover validation, empty batch, float oversampling key, odd filter_length, cold concurrency, pickle."""
    fb = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    rng = np.random.default_rng(23)

    # Validation errors
    with pytest.raises(ValueError, match="dimension"):
        fb.synthesis(1.0)
    with pytest.raises(TypeError, match="real-valued"):
        fb.synthesis(np.ones((2, fb.n_bands), dtype=np.complex128))
    with pytest.raises(ValueError, match="must match"):
        fb.synthesis(np.ones((3, fb.n_bands - 1)))
    with pytest.raises(ValueError, match="must match"):
        fb.synthesis(np.ones((3, fb.n_bands + 1)))
    with pytest.raises(ValueError, match="filter_length"):
        fb.synthesis(np.ones((2, fb.n_bands)), filter_length=0)
    with pytest.raises(TypeError, match="filter_length"):
        fb.synthesis(np.ones((2, fb.n_bands)), filter_length=True)
    with pytest.raises(ValueError, match="oversampling"):
        fb.synthesis(np.ones((2, fb.n_bands)), oversampling=0)
    with pytest.raises(ValueError, match="oversampling"):
        fb.synthesis(np.ones((2, fb.n_bands)), oversampling=0.5)
    with pytest.raises(TypeError, match="oversampling"):
        fb.synthesis(np.ones((2, fb.n_bands)), oversampling=True)

    # Empty batch
    empty_out = fb.synthesis(np.zeros((0, fb.n_bands), dtype=np.float32))
    assert empty_out.shape == (0, fb.n_fft) and empty_out.dtype == np.float32

    # Non-default / odd filter_length (both linear & min_phase) and float oversampling=1.5 vs 1
    c = rng.uniform(0.1, 1.0, size=(4, fb.n_bands))
    ir_odd = fb.synthesis(c, filter_length=129)
    assert ir_odd.shape == (4, 129) and np.all(np.isfinite(ir_odd))
    ir_odd_mp = fb.synthesis(c, filter_length=129, min_phase=True)
    assert ir_odd_mp.shape == (4, 129) and np.all(np.isfinite(ir_odd_mp))

    ir_os1 = fb.synthesis(c, oversampling=1)
    ir_os15 = fb.synthesis(c, oversampling=1.5)
    fb_fresh = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    np.testing.assert_array_equal(ir_os15, fb_fresh.synthesis(c, oversampling=1.5))
    assert not np.array_equal(ir_os1, ir_os15)

    # Cold-cache concurrent synthesis across 4 threads
    fb_cold = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    assert len(fb_cold._synthesis_basis_cache) == 0
    batch = rng.uniform(0.1, 1.0, size=(16, fb.n_bands))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: fb_cold.synthesis(batch), range(8)))
    for r in results[1:]:
        np.testing.assert_array_equal(r, results[0])

    # Cached basis is read-only
    basis = next(iter(fb_cold._synthesis_basis_cache.values()))
    with pytest.raises(ValueError):
        basis[0, 0] = 0.0

    # Pickle / deepcopy round-trip works cleanly
    fb_unpickled = pickle.loads(pickle.dumps(fb_cold))
    fb_copied = copy.deepcopy(fb_cold)
    np.testing.assert_array_equal(fb_unpickled.synthesis(batch), results[0])
    np.testing.assert_array_equal(fb_copied.synthesis(batch), results[0])


def test_parallel_stage3_hybrid_ism_rt_determinism_and_paths():
    """Parallel Stage 1/2/3 hybrid ISM+RT must match across num_threads (including Generator seed)."""
    geo = _make_nonconvex_room(n_sides=32, height=4.5, multiband=True)
    d1 = Cardioid(orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True))
    d2 = Cardioid(orientation=DirectionVector(azimuth=180, colatitude=90, degrees=True))
    sh = RealSphericalHarmonicsDirectivity(m=1, n=1)

    sources = [
        Source([10.0, 11.0, 1.6]),
        Source([13.5, 13.0, 1.6], directivity=d1),
    ]
    mics = [
        Microphone([8.5, 10.0, 1.5], directivity=[None, d1]),
        Microphone([14.5, 10.5, 1.5], directivity=[d1, d2]),
        Microphone([11.5, 14.5, 1.5], directivity=sh),
        Microphone([12.5, 8.5, 1.5]),
    ]

    sim_1 = Simulator(
        geo,
        fs=16000,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=800, receiver_radius=0.5, time_thres=0.4),
        num_threads=1,
    )
    sim_4 = Simulator(
        geo,
        fs=16000,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=800, receiver_radius=0.5, time_thres=0.4),
        num_threads=4,
    )

    # Also test passing a np.random.Generator directly (must advance identically!)
    rng_1 = np.random.default_rng(314)
    rng_4 = np.random.default_rng(314)
    r1 = sim_1.compute_rir(
        sources, mics, seed=rng_1, return_components=True, return_paths=True
    )
    r4 = sim_4.compute_rir(
        sources, mics, seed=rng_4, return_components=True, return_paths=True
    )

    assert np.any(r1.ism_rirs != 0.0) and np.any(r1.rt_rirs != 0.0)
    np.testing.assert_array_equal(r4.lengths, r1.lengths)
    np.testing.assert_array_equal(r4.ism_rirs, r1.ism_rirs)
    np.testing.assert_array_equal(r4.rt_rirs, r1.rt_rirs)
    np.testing.assert_array_equal(r4.rirs, r1.rirs)
    assert r4.ism_paths == r1.ism_paths
    assert r4.ism_paths[0].reconstruct_paths(mic=0, max_order=2) == r1.ism_paths[
        0
    ].reconstruct_paths(mic=0, max_order=2)
    # Generator state advanced identically
    assert rng_1.integers(0, 10**9) == rng_4.integers(0, 10**9)

    # Also test inner_threads > 1 (1 RT job, 2 pairs with num_threads=4) and RT-only + HPF pool
    sim_rt_1 = Simulator(
        geo,
        fs=16000,
        ism=None,
        rt=RayTracingConfig(n_rays=600, receiver_radius=0.5, time_thres=0.4),
        num_threads=1,
    )
    sim_rt_4 = Simulator(
        geo,
        fs=16000,
        ism=None,
        rt=RayTracingConfig(n_rays=600, receiver_radius=0.5, time_thres=0.4),
        num_threads=4,
    )
    rt1_single = sim_rt_1.compute_rir(sources[:1], mics[:1], seed=77)
    rt4_single = sim_rt_4.compute_rir(sources[:1], mics[:1], seed=77)
    np.testing.assert_allclose(rt4_single.rirs, rt1_single.rirs, rtol=1e-12, atol=1e-12)

    rt1_many = sim_rt_1.compute_rir(sources, mics, seed=77)
    rt4_many = sim_rt_4.compute_rir(sources, mics, seed=77)
    np.testing.assert_array_equal(rt4_many.rirs, rt1_many.rirs)


@pytest.mark.parametrize("min_phase", [False, True])
def test_parallel_stage3_binaural_hrtf_ism_multiband_and_singleband(min_phase):
    """Parallel Stage 3B handles multiband & single-band HRTF ISM (Case 3) accurately."""
    rng = np.random.default_rng(7)
    fs = 16000
    pts = pra.doa.fibonacci_spherical_sampling(64)
    grid = pra.doa.GridSphere(
        spherical_points=np.vstack(
            (np.arctan2(pts[1], pts[0]), np.arccos(np.clip(pts[2], -1.0, 1.0)))
        )
    )
    ir_l = rng.standard_normal((64, 128)).astype(np.float64)
    ir_r = rng.standard_normal((64, 128)).astype(np.float64)

    mics_hrtf = []
    shared_tree = None
    for i in range(6):
        ori = Rotation3D([0.0, i * 60.0], "yz", degrees=True)
        dl = MeasuredDirectivity(ori, grid, ir_l, fs, _local_kdtree=shared_tree)
        shared_tree = dl._local_kdtree
        dr = MeasuredDirectivity(ori, grid, ir_r, fs, _local_kdtree=shared_tree)
        mics_hrtf.append(Microphone([2.0 + i * 0.6, 3.0, 1.5], directivity=[dl, dr]))

    for mat, order in (
        # Single-band Case 3 with max_order=1 (7 images x 24 pairs = 168 < 4096, >= 64):
        # isolates the has_ir_dir pool trigger branch.
        (pra.Material(0.25), 1),
        (
            pra.Material(
                {
                    "coeffs": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
                    "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
                },
                scattering=0.1,
            ),
            3,
        ),
    ):
        geo = ShoeBoxGeometry([7.0, 5.5, 3.2], materials=mat)
        src_dir = MeasuredDirectivity(
            Rotation3D([0.0, 30.0], "yz", degrees=True),
            grid,
            ir_l,
            fs,
            _local_kdtree=shared_tree,
        )
        srcs = [
            Source([1.2, 1.5, 1.5]),
            Source([5.8, 1.5, 1.5], directivity=src_dir),
        ]

        sim_1 = Simulator(
            geo,
            fs=fs,
            ism=ISMConfig(max_order=order),
            rt=None,
            rir=RIRConfig(min_phase=min_phase),
            num_threads=1,
        )
        sim_4 = Simulator(
            geo,
            fs=fs,
            ism=ISMConfig(max_order=order),
            rt=None,
            rir=RIRConfig(min_phase=min_phase),
            num_threads=4,
        )

        r1 = sim_1.compute_rir(srcs, mics_hrtf)
        r4 = sim_4.compute_rir(srcs, mics_hrtf)
        assert np.any(r1.rirs != 0.0)
        np.testing.assert_array_equal(r4.rirs, r1.rirs)
        np.testing.assert_array_equal(r4.lengths, r1.lengths)

    # Also verify use_rand_ism=True determinism across num_threads (single-band >= 4096 images)
    geo_rand = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.2))
    srcs_rand = [Source([1.5, 1.5, 1.5]), Source([4.5, 3.5, 1.5])]
    mics_rand = [Microphone([2.0 + i * 0.5, 2.5, 1.5]) for i in range(4)]
    sim_r1 = Simulator(
        geo_rand,
        fs=fs,
        ism=ISMConfig(max_order=8, use_rand_ism=True, max_rand_disp=0.05),
        rt=None,
        num_threads=1,
    )
    sim_r4 = Simulator(
        geo_rand,
        fs=fs,
        ism=ISMConfig(max_order=8, use_rand_ism=True, max_rand_disp=0.05),
        rt=None,
        num_threads=4,
    )
    rr1 = sim_r1.compute_rir(srcs_rand, mics_rand, seed=42)
    rr4 = sim_r4.compute_rir(srcs_rand, mics_rand, seed=42)
    np.testing.assert_array_equal(rr4.rirs, rr1.rirs)
    np.testing.assert_array_equal(rr4.lengths, rr1.lengths)


def test_ism_compat_octave_bands_factory_mixed_dtype_and_workers_zero():
    """Cover OctaveBandsFactory.combine_bands, 1D/2D/3D/mixed-dtype multi_convolve, workers, and Case 3 f32 accuracy."""
    rng = np.random.default_rng(0)
    a32 = rng.standard_normal((8, 64)).astype(np.float32)
    b32 = rng.standard_normal((8, 32)).astype(np.float32)
    b64 = b32.astype(np.float64)

    # workers=0 clamps to 1; workers=-1 delegates to scipy.fft all-CPUs and matches
    np.testing.assert_array_equal(
        multi_convolve(a32, b32, workers=0), multi_convolve(a32, b32, workers=1)
    )
    np.testing.assert_allclose(
        multi_convolve(a32, b32, workers=-1),
        multi_convolve(a32, b32, workers=1),
        rtol=1e-6,
        atol=1e-6,
    )

    # 1D and 3D inputs work cleanly without IndexError or silent truncation
    v1 = rng.standard_normal(45)
    v2 = rng.standard_normal(19)
    np.testing.assert_allclose(
        multi_convolve(v1, v2), np.convolve(v1, v2), rtol=1e-12, atol=1e-12
    )
    t1 = rng.standard_normal((2, 3, 40))
    t2 = rng.standard_normal((2, 3, 25))
    t_conv = multi_convolve(t1, t2)
    assert t_conv.shape == (2, 3, 64)
    for i in range(2):
        for j in range(3):
            np.testing.assert_allclose(
                t_conv[i, j], np.convolve(t1[i, j], t2[i, j]), rtol=1e-12, atol=1e-12
            )

    # Mixed float32 + float64 inputs must not raise UFuncTypeError and match float64 reference
    conv_mixed = multi_convolve(a32, b64)
    conv_f64 = multi_convolve(a32.astype(np.float64), b64)
    assert conv_mixed.dtype == np.float64
    np.testing.assert_allclose(conv_mixed, conv_f64, rtol=1e-12, atol=1e-12)

    # Case 3 float32 multi_convolve accuracy vs float64 reference
    conv_f32 = multi_convolve(a32, b32)
    assert conv_f32.dtype == np.float32
    np.testing.assert_allclose(conv_f32, conv_f64, rtol=1e-5, atol=1e-5)

    # compute_ism_rir works with legacy OctaveBandsFactory as well as AntoniOctaveFilterBank
    mat_mb = pra.Material(
        {
            "coeffs": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        }
    )
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=mat_mb)
    mic = np.array([4.0, 3.0, 1.5], dtype=np.float32)
    src_pos = np.array([1.5, 1.5, 1.5], dtype=np.float32)

    for fb in (
        AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512),
        OctaveBandsFactory(base_frequency=125.0, fs=16000, n_fft=512),
    ):
        cpp_geo = geo.compile(octave_bands=fb)
        ism_res = cpp_geo.image_source_model(src_pos, mic[None, :], 2, False)
        src_view = SimpleNamespace(
            images=np.array(ism_res.images, dtype=np.float32),
            damping=np.array(ism_res.attenuations, dtype=np.float32),
            directivity=None,
        )
        vis = np.array(ism_res.visible_mics, dtype=bool)[0]
        sdirs = np.zeros((3, ism_res.n_images), dtype=np.float32)
        r0 = compute_ism_rir(
            src_view, mic, None, sdirs, vis, 81, 343.0, 16000, fb, num_threads=0
        )
        r1 = compute_ism_rir(
            src_view, mic, None, sdirs, vis, 81, 343.0, 16000, fb, num_threads=1
        )
        assert np.any(r0 != 0.0)
        np.testing.assert_array_equal(r0, r1)

        # All-False visibility mask returns zero buffer of length fdl
        r_none = compute_ism_rir(
            src_view,
            mic,
            None,
            sdirs,
            np.zeros_like(vis),
            81,
            343.0,
            16000,
            fb,
            num_threads=2,
        )
        np.testing.assert_array_equal(r_none, np.zeros(81, dtype=np.float32))
