"""Comprehensive tests for the stateless 3D simulation API (pyroomacoustics.simulation)."""

import concurrent.futures

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics import (
    AnechoicGeometry,
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    RIRConfig,
    RoomGeometry,
    ShoeBoxGeometry,
    Simulator,
    Source,
    compute_rir,
    plot_rir,
    plot_scene,
)


def _cube_mesh(lx=5.0, ly=4.0, lz=3.0):
    """Outward-wound triangular mesh for a [0, lx] x [0, ly] x [0, lz] box."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [lx, 0.0, 0.0],  # 1
            [lx, ly, 0.0],  # 2
            [0.0, ly, 0.0],  # 3
            [0.0, 0.0, lz],  # 4
            [lx, 0.0, lz],  # 5
            [lx, ly, lz],  # 6
            [0.0, ly, lz],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # floor (-z)
            [0, 3, 2],
            [0, 2, 1],
            # ceiling (+z)
            [4, 5, 6],
            [4, 6, 7],
            # south (-y)
            [0, 1, 5],
            [0, 5, 4],
            # north (+y)
            [3, 7, 6],
            [3, 6, 2],
            # west (-x)
            [0, 4, 7],
            [0, 7, 3],
            # east (+x)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def test_shoebox_ism_parity_with_legacy():
    dims = [6.0, 5.0, 3.0]
    fs = 16000
    src_pos = [1.5, 2.0, 1.2]
    mic_pos = [[4.0, 3.0, 1.5], [2.5, 4.0, 2.0]]

    # Legacy Room
    legacy = pra.ShoeBox(dims, fs=fs, materials=pra.Material(0.25), max_order=3)
    legacy.add_source(src_pos)
    legacy.add_microphone_array(np.array(mic_pos).T)
    legacy.compute_rir()

    # Stateless API
    geo = ShoeBoxGeometry(dims, materials=pra.Material(0.25))
    res = compute_rir(
        geo,
        src_pos,
        mic_pos,
        fs=fs,
        ism=ISMConfig(max_order=3),
    )

    assert res.rirs.shape[:2] == (2, 1)
    assert res.fs == fs
    jagged = res.to_jagged()
    for m in range(2):
        np.testing.assert_allclose(jagged[m][0], legacy.rir[m][0], rtol=1e-6, atol=1e-7)


def test_shoebox_multiband_air_abs_and_material_immutability():
    dims = [7.0, 5.5, 3.2]
    fs = 16000
    mat = pra.Material("hard_surface")
    orig_abs = list(mat.energy_absorption["coeffs"])
    orig_freqs = list(mat.energy_absorption["center_freqs"])

    geo = ShoeBoxGeometry(dims, materials=mat)
    med = Medium(temperature=22.0, humidity=55.0, air_absorption=True)
    sim = Simulator(
        geo,
        fs=fs,
        medium=med,
        ism=ISMConfig(max_order=2),
        rir=RIRConfig(min_phase=True),
    )
    res = sim.compute_rir([1.5, 1.5, 1.5], [[5.0, 4.0, 1.6]])

    # Caller's Material must NEVER be mutated by geometry or simulator creation.
    assert list(mat.energy_absorption["coeffs"]) == orig_abs
    assert list(mat.energy_absorption["center_freqs"]) == orig_freqs

    # Same geometry can be reused at a different fs with no mutation issues.
    sim_48k = Simulator(geo, fs=48000, medium=med, ism=ISMConfig(max_order=1))
    res_48k = sim_48k.compute_rir([1.5, 1.5, 1.5], [[5.0, 4.0, 1.6]])
    assert res_48k.fs == 48000
    assert res_48k.n_samples > 0

    # Parity vs legacy ShoeBox
    legacy = pra.ShoeBox(
        dims,
        fs=fs,
        materials=pra.Material("hard_surface"),
        max_order=2,
        temperature=22.0,
        humidity=55.0,
        air_absorption=True,
        min_phase=True,
    )
    legacy.add_source([1.5, 1.5, 1.5])
    legacy.add_microphone([5.0, 4.0, 1.6])
    legacy.compute_rir()

    np.testing.assert_allclose(
        res.to_jagged()[0][0], legacy.rir[0][0], rtol=1e-5, atol=1e-6
    )


def test_non_convex_footprint_parity_with_legacy():
    # L-shaped room footprint, row-major (N, 2)
    corners_n2 = np.array(
        [[0.0, 0.0], [0.0, 4.0], [2.0, 4.0], [2.0, 2.0], [5.0, 2.0], [5.0, 0.0]]
    )
    height = 3.0
    fs = 16000
    src = [1.0, 1.0, 1.5]
    mics = [[1.0, 3.0, 1.5], [4.0, 1.0, 1.5]]

    # Legacy Room.from_corners + extrude
    legacy = pra.Room.from_corners(
        corners_n2.T, fs=fs, materials=pra.Material(0.2), max_order=2
    )
    legacy.extrude(height, materials=pra.Material(0.2))
    legacy.add_source(src)
    legacy.add_microphone_array(np.array(mics).T)
    legacy.compute_rir()

    # Stateless RoomGeometry.from_footprint
    geo = RoomGeometry.from_footprint(corners_n2, height, materials=pra.Material(0.2))
    assert np.isclose(geo.volume, legacy.volume)
    assert geo.is_inside([1.0, 1.0, 1.5])
    assert not geo.is_inside([3.5, 3.5, 1.5])
    mask = geo.is_inside([[1.0, 1.0, 1.5], [3.5, 3.5, 1.5]])
    np.testing.assert_array_equal(mask, [True, False])
    assert np.isclose(geo.rt60_theory("sabine"), legacy.rt60_theory("sabine"))
    assert np.isclose(geo.rt60_theory("eyring"), legacy.rt60_theory("eyring"))

    res = compute_rir(geo, src, mics, fs=fs, ism=ISMConfig(max_order=2))
    jagged = res.to_jagged()
    for m in range(2):
        np.testing.assert_allclose(jagged[m][0], legacy.rir[m][0], rtol=1e-5, atol=1e-6)


def test_mesh_geometry_parity_with_legacy():
    verts, faces = _cube_mesh(5.0, 4.0, 3.0)
    fs = 16000
    src = [1.0, 1.5, 1.2]
    mic = [3.5, 2.5, 1.8]

    legacy = pra.Room.from_mesh(
        verts, faces, materials=pra.Material(0.3), fs=fs, max_order=2
    )
    legacy.add_source(src)
    legacy.add_microphone(mic)
    legacy.compute_rir()

    geo = RoomGeometry.from_mesh(verts, faces, materials=pra.Material(0.3))
    assert np.isclose(geo.volume, 60.0)
    res = compute_rir(geo, src, mic, fs=fs, ism=ISMConfig(max_order=2))
    np.testing.assert_allclose(
        res.to_jagged()[0][0], legacy.rir[0][0], rtol=1e-5, atol=1e-6
    )


def test_anechoic_parity_with_legacy():
    fs = 16000
    src = [1.0, 2.0, -3.0]
    mics = [[0.1, 0.1, 0.0], [-0.1, 0.1, 0.0]]

    legacy = pra.AnechoicRoom(dim=3, fs=fs)
    legacy.add_source(src)
    legacy.add_microphone_array(np.array(mics).T)
    legacy.compute_rir()

    geo = AnechoicGeometry()
    assert geo.is_inside([100.0, -50.0, 20.0])
    assert geo.rt60_theory() == 0.0

    with pytest.raises(ValueError, match="Ray tracing"):
        Simulator(geo, fs=fs, rt=RayTracingConfig(n_rays=100))

    res = compute_rir(geo, src, mics, fs=fs)
    jagged = res.to_jagged()
    for m in range(2):
        np.testing.assert_allclose(jagged[m][0], legacy.rir[m][0], rtol=1e-6, atol=1e-7)


def test_directivities_ism_and_hybrid_rt():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3, 0.1))
    fs = 16000

    src_dir = pra.Cardioid(
        orientation=pra.DirectionVector(azimuth=0, colatitude=90, degrees=True),
    )
    mic_dir = pra.HyperCardioid(
        orientation=pra.DirectionVector(azimuth=180, colatitude=90, degrees=True),
    )

    legacy = pra.ShoeBox(
        [6.0, 5.0, 3.0], fs=fs, materials=pra.Material(0.3, 0.1), max_order=2
    )
    legacy.add_source([1.5, 2.5, 1.5], directivity=src_dir)
    legacy.add_microphone([4.5, 2.5, 1.5], directivity=mic_dir)
    legacy.compute_rir()

    res_ism = compute_rir(
        geo,
        [Source([1.5, 2.5, 1.5], directivity=src_dir)],
        [Microphone([4.5, 2.5, 1.5], directivity=mic_dir)],
        fs=fs,
        ism=ISMConfig(max_order=2),
    )
    np.testing.assert_allclose(
        res_ism.to_jagged()[0][0], legacy.rir[0][0], rtol=1e-5, atol=1e-6
    )

    # Also verify hybrid ISM + RT with directive source and mic
    res_hyb = compute_rir(
        geo,
        [Source([1.5, 2.5, 1.5], directivity=src_dir)],
        [Microphone([4.5, 2.5, 1.5], directivity=mic_dir)],
        fs=fs,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=1000, time_thres=1.0, receiver_n_directions=120),
        seed=7,
        return_components=True,
    )
    assert res_hyb.ism_rirs is not None
    assert res_hyb.rt_rirs is not None
    assert np.any(res_hyb.rt_rirs != 0.0)


def test_zero_global_state_leakage():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.25, 0.15))
    src = [1.5, 2.0, 1.3]
    mic = [4.2, 3.1, 1.6]

    sim = Simulator(
        geo,
        fs=16000,
        ism=ISMConfig(max_order=2, use_rand_ism=True),
        rt=RayTracingConfig(n_rays=1500, time_thres=1.0),
        rir=RIRConfig(hpf_enable=True, hpf_fc=10.0),
        num_threads=2,
    )
    ref = sim.compute_rir(src, mic, seed=42)

    # Mutate every global constant and global RNG aggressively
    saved = {
        k: pra.constants.get(k)
        for k in [
            "c",
            "frac_delay_length",
            "sinc_lut_granularity",
            "rir_hpf_enable",
            "rir_hpf_fc",
            "octave_bands_n_fft",
            "num_threads",
        ]
    }
    try:
        pra.constants.set("c", 500.0)
        pra.constants.set("frac_delay_length", 21)
        pra.constants.set("sinc_lut_granularity", 5)
        pra.constants.set("rir_hpf_enable", False)
        pra.constants.set("rir_hpf_fc", 200.0)
        pra.constants.set("octave_bands_n_fft", 128)
        pra.constants.set("num_threads", 1)
        pra.random.seed(999999)
        _ = pra.random.get_rng().random(100)

        # Existing Simulator and newly created Simulator must be completely unaffected
        out_same_sim = sim.compute_rir(src, mic, seed=42)
        np.testing.assert_array_equal(out_same_sim.rirs, ref.rirs)

        sim2 = Simulator(
            geo,
            fs=16000,
            ism=ISMConfig(max_order=2, use_rand_ism=True),
            rt=RayTracingConfig(n_rays=1500, time_thres=1.0),
            rir=RIRConfig(hpf_enable=True, hpf_fc=10.0),
            num_threads=2,
        )
        out_new_sim = sim2.compute_rir(src, mic, seed=42)
        np.testing.assert_array_equal(out_new_sim.rirs, ref.rirs)
    finally:
        for k, v in saved.items():
            pra.constants.set(k, v)


def test_thread_safety_concurrent_compute_rir():
    geo = RoomGeometry.from_footprint(
        [[0.0, 0.0], [0.0, 5.0], [3.0, 5.0], [3.0, 2.5], [6.0, 2.5], [6.0, 0.0]],
        height=3.0,
        materials=pra.Material(0.25, 0.15),
    )
    sim = Simulator(
        geo,
        fs=16000,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=1200, time_thres=0.8),
        num_threads=2,
    )

    jobs = [
        ([1.0 + 0.1 * i, 1.0, 1.5], [[1.5, 4.0, 1.5], [5.0, 1.0, 1.5]], 1000 + i)
        for i in range(6)
    ]

    seq_results = [sim.compute_rir(s, m, seed=sd) for s, m, sd in jobs]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        par_results = list(
            pool.map(lambda job: sim.compute_rir(job[0], job[1], seed=job[2]), jobs)
        )

    for seq, par in zip(seq_results, par_results):
        np.testing.assert_array_equal(par.rirs, seq.rirs)
        np.testing.assert_array_equal(par.lengths, seq.lengths)


def test_return_components_and_paths():
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3, 0.1))
    res = compute_rir(
        geo,
        [[1.0, 1.0, 1.2], [2.0, 3.0, 1.5]],
        [[4.0, 2.0, 1.4]],
        fs=16000,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=800, time_thres=0.8),
        rir=RIRConfig(hpf_enable=False),
        seed=123,
        return_components=True,
        return_paths=True,
    )
    assert res.rirs.shape[:2] == (1, 2)
    assert res.ism_rirs is not None
    assert res.rt_rirs is not None
    # Without HPF, total RIR equals ISM + RT
    for s in range(2):
        n_ism = res.ism_rirs.shape[2]
        n_rt = res.rt_rirs.shape[2]
        combined = np.zeros(res.n_samples)
        combined[:n_ism] += res.ism_rirs[0, s]
        combined[:n_rt] += res.rt_rirs[0, s]
        np.testing.assert_allclose(res.rirs[0, s], combined, rtol=1e-6, atol=1e-7)

    assert res.ism_paths is not None
    assert len(res.ism_paths) == 2
    p0 = res.ism_paths[0]
    assert p0.images.ndim == 2 and p0.images.shape[1] == 3
    assert p0.orders_xyz.shape == p0.images.shape
    assert p0.source_directions.shape == (1, p0.images.shape[0], 3)


def test_render_parity_and_features():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3))
    fs = 16000
    rng = np.random.default_rng(0)
    s0 = rng.standard_normal(4000)
    s1 = rng.standard_normal(3000)

    srcs = [Source([1.0, 1.5, 1.2], delay=0.05), Source([4.5, 3.5, 1.8], delay=0.0)]
    mics = [[2.5, 2.5, 1.5], [3.5, 2.0, 1.5]]

    # Legacy reference
    legacy = pra.ShoeBox(
        [6.0, 5.0, 3.0], fs=fs, materials=pra.Material(0.3), max_order=2
    )
    legacy.add_source([1.0, 1.5, 1.2], signal=s0, delay=0.05)
    legacy.add_source([4.5, 3.5, 1.8], signal=s1, delay=0.0)
    legacy.add_microphone_array(np.array(mics).T)
    legacy_premix = legacy.simulate(return_premix=True)

    # New stateless API
    res = compute_rir(geo, srcs, mics, fs=fs, ism=ISMConfig(max_order=2))
    mixed, premix = res.render([s0, s1], return_premix=True)

    np.testing.assert_allclose(premix, legacy_premix, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(mixed, legacy.mic_array.signals, rtol=1e-6, atol=1e-7)

    # SNR + deterministic seed
    noisy_a = res.render([s0, s1], snr=15.0, ref_mic=0, seed=77)
    noisy_b = res.render([s0, s1], snr=15.0, ref_mic=0, seed=77)
    np.testing.assert_array_equal(noisy_a, noisy_b)

    # Custom callback_mix
    cb_out = res.render([s0, s1], callback_mix=lambda pm: np.sum(pm, axis=0) * 2.0)
    np.testing.assert_allclose(cb_out, mixed * 2.0)

    # Single-source 1D signal shortcut
    res1 = compute_rir(geo, [1.0, 1.5, 1.2], mics, fs=fs, ism=ISMConfig(max_order=2))
    out1 = res1.render(s0)
    assert out1.shape[0] == 2


def test_measure_rt60_hybrid():
    geo = ShoeBoxGeometry([8.0, 6.0, 3.5], materials=pra.Material(0.25, 0.2))
    res = compute_rir(
        geo,
        [2.0, 2.0, 1.5],
        [[6.0, 4.0, 1.5]],
        fs=16000,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=4000, time_thres=2.0),
        seed=42,
    )
    rt60_meas = res.measure_rt60(decay_db=30.0)
    rt60_th = geo.rt60_theory("eyring")
    assert rt60_meas.shape == (1, 1)
    assert abs(rt60_meas[0, 0] - rt60_th) / rt60_th < 0.2


def test_strict_row_major_validation():
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0])

    # Reject 2D coordinates
    with pytest.raises(ValueError, match=r"\(3,\)"):
        Source([1.0, 2.0])
    with pytest.raises(ValueError, match=r"\(3,\)"):
        Microphone([1.0, 2.0])
    with pytest.raises(ValueError, match=r"\(3,\)"):
        ShoeBoxGeometry([5.0, 4.0])

    # Reject legacy (3, 4) column-major array
    col_major = np.ones((3, 4))
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        compute_rir(geo, [1.0, 1.0, 1.0], col_major)

    # Reject empty transducers
    with pytest.raises(ValueError, match="empty"):
        compute_rir(geo, [], [[1.0, 1.0, 1.0]])

    # Reject source outside room
    with pytest.raises(ValueError, match="outside the room"):
        compute_rir(geo, [10.0, 1.0, 1.0], [2.0, 2.0, 1.5])


def test_plotting_3d_top_and_rir():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3))
    res = compute_rir(
        geo,
        [1.5, 2.0, 1.2],
        [[3.5, 2.5, 1.5]],
        fs=8000,
        ism=ISMConfig(max_order=1),
        return_paths=True,
    )

    fig3d, ax3d = plot_scene(
        geo,
        sources=[1.5, 2.0, 1.2],
        mics=[[3.5, 2.5, 1.5]],
        result=res,
        img_order=1,
        view="3d",
    )
    assert fig3d is not None and ax3d is not None
    plt.close(fig3d)

    fig2d, ax2d = plot_scene(
        geo,
        sources=[1.5, 2.0, 1.2],
        mics=[[3.5, 2.5, 1.5]],
        result=res,
        img_order=1,
        view="top",
    )
    assert fig2d is not None and ax2d is not None
    plt.close(fig2d)

    for kind in ("ir", "tf", "spec"):
        fig, axes = plot_rir(res, kind=kind, seed=0)
        assert fig is not None and axes is not None
        plt.close(fig)


def test_legacy_room_to_geometry_and_simulator_bridge():
    # 3D ShoeBox bridge
    sb = pra.ShoeBox(
        [6.0, 5.0, 3.0],
        fs=16000,
        materials=pra.Material("hard_surface"),
        max_order=2,
        air_absorption=True,
    )
    sb.add_source([1.5, 2.0, 1.2])
    sb.add_microphone([4.0, 3.5, 1.6])
    sb.compute_rir()

    geo_sb = sb.to_geometry()
    assert isinstance(geo_sb, ShoeBoxGeometry)
    sim_sb = sb.to_simulator()
    res_sb = sim_sb.compute_rir([1.5, 2.0, 1.2], [4.0, 3.5, 1.6])
    np.testing.assert_allclose(
        res_sb.to_jagged()[0][0], sb.rir[0][0], rtol=1e-5, atol=1e-6
    )
    rr = sb.to_rir_result()
    np.testing.assert_array_equal(rr.to_jagged()[0][0], sb.rir[0][0])

    # 3D AnechoicRoom bridge
    ane = pra.AnechoicRoom(dim=3, fs=16000)
    assert isinstance(ane.to_geometry(), AnechoicGeometry)

    # 2D rooms reject to_geometry
    sb2 = pra.ShoeBox([5.0, 4.0], fs=16000)
    with pytest.raises(ValueError, match="3D-only"):
        sb2.to_geometry()
