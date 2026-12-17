"""Tests for parallel general-mesh ISM, fast cached octave-band synthesis, and parallel Stage 3 RIR synthesis."""

import concurrent.futures

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.acoustics import (
    AntoniOctaveFilterBank,
    magnitude_response_to_minimum_phase,
)
from pyroomacoustics.directivities import (
    Cardioid,
    DirectionVector,
    MeasuredDirectivity,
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

    # Edge cases: max_order=0, max_order=-1, empty mic array
    r0 = cpp_geo.image_source_model(src, mics, 0, is_hybrid, 4)
    assert r0.n_images == 1
    r_neg = cpp_geo.image_source_model(src, mics, -1, is_hybrid, 4)
    assert r_neg.n_images == 0
    r_empty = cpp_geo.image_source_model(
        src, np.zeros((0, 3), dtype=np.float32), 2, is_hybrid, 4
    )
    assert r_empty.n_images == 0


@pytest.mark.parametrize("min_phase", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_octave_filterbank_cached_synthesis_matches_wavelet_reference(min_phase, dtype):
    """Cached basis-matrix synthesis must match direct wavelet_analysis/synthesis."""
    fb = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    rng = np.random.default_rng(17)

    for shape in ((fb.n_bands,), (12, fb.n_bands), (2, 4, fb.n_bands)):
        coeffs = rng.uniform(0.05, 1.0, size=shape).astype(dtype)
        out = fb.synthesis(coeffs, min_phase=min_phase)
        assert out.shape == shape[:-1] + (fb.n_fft,)
        if not min_phase:
            assert out.dtype == dtype

        # Reference via explicit wavelet_analysis + wavelet_synthesis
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

    # Validation & concurrency
    with pytest.raises(ValueError, match="exceeding"):
        fb.synthesis(np.ones((3, fb.n_bands + 1), dtype=dtype))

    batch = rng.uniform(0.1, 1.0, size=(32, fb.n_bands)).astype(dtype)
    expected = fb.synthesis(batch, min_phase=min_phase)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: fb.synthesis(batch, min_phase=min_phase), range(8))
        )
    for r in results:
        np.testing.assert_array_equal(r, expected)


def test_parallel_stage3_hybrid_ism_rt_determinism_and_paths():
    """Parallel Stage 1/2/3 hybrid ISM+RT must be bit-for-bit invariant across num_threads."""
    geo = _make_nonconvex_room(n_sides=32, height=4.5, multiband=True)
    d1 = Cardioid(orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True))
    d2 = Cardioid(orientation=DirectionVector(azimuth=180, colatitude=90, degrees=True))

    sources = [
        Source([10.0, 11.0, 1.6]),
        Source([13.5, 13.0, 1.6], directivity=d1),
    ]
    mics = [
        Microphone([8.5, 10.0, 1.5], directivity=[None, d1]),
        Microphone([14.5, 10.5, 1.5], directivity=[d1, d2]),
        Microphone([11.5, 14.5, 1.5]),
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

    r1 = sim_1.compute_rir(
        sources, mics, seed=314, return_components=True, return_paths=True
    )
    r4 = sim_4.compute_rir(
        sources, mics, seed=314, return_components=True, return_paths=True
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


@pytest.mark.parametrize("min_phase", [False, True])
def test_parallel_stage3_binaural_hrtf_ism_and_high_order_shoebox(min_phase):
    """Parallel Stage 3B handles HRTF ISM (Case 3) and high-order ShoeBox ISM deterministically."""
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

    mat_mb = pra.Material(
        {
            "coeffs": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        },
        scattering=0.1,
    )
    geo = ShoeBoxGeometry([7.0, 5.5, 3.2], materials=mat_mb)
    srcs = [Source([1.2, 1.5, 1.5]), Source([5.8, 1.5, 1.5])]

    sim_1 = Simulator(
        geo,
        fs=fs,
        ism=ISMConfig(max_order=4),
        rt=None,
        rir=RIRConfig(min_phase=min_phase),
        num_threads=1,
    )
    sim_4 = Simulator(
        geo,
        fs=fs,
        ism=ISMConfig(max_order=4),
        rt=None,
        rir=RIRConfig(min_phase=min_phase),
        num_threads=4,
    )

    r1 = sim_1.compute_rir(srcs, mics_hrtf)
    r4 = sim_4.compute_rir(srcs, mics_hrtf)
    assert np.any(r1.rirs != 0.0)
    np.testing.assert_array_equal(r4.rirs, r1.rirs)
    np.testing.assert_array_equal(r4.lengths, r1.lengths)


def test_ism_workers_zero_guard():
    """multi_convolve and compute_ism_rir handle workers=0 / num_threads=0 cleanly."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 64)).astype(np.float32)
    b = rng.standard_normal((8, 32)).astype(np.float32)
    np.testing.assert_array_equal(
        multi_convolve(a, b, workers=0), multi_convolve(a, b, workers=1)
    )

    geo = ShoeBoxGeometry(
        [6.0, 5.0, 3.0],
        materials=pra.Material(
            {
                "coeffs": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
            }
        ),
    )
    fb = AntoniOctaveFilterBank(base_frequency=125.0, fs=16000, n_fft=512)
    cpp_geo = geo.compile(octave_bands=fb)
    mic = np.array([4.0, 3.0, 1.5], dtype=np.float32)
    ism_res = cpp_geo.image_source_model(
        np.array([1.5, 1.5, 1.5], dtype=np.float32), mic[None, :], 2, False
    )
    from types import SimpleNamespace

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
    np.testing.assert_array_equal(r0, r1)
