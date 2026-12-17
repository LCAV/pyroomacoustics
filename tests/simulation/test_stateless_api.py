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

    # Stateless RoomGeometry.from_floorplan
    geo = RoomGeometry.from_floorplan(corners_n2, height, materials=pra.Material(0.2))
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
    geo = RoomGeometry.from_floorplan(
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

    srcs = [Source([1.0, 1.5, 1.2]), Source([4.5, 3.5, 1.8])]
    mics = [[2.5, 2.5, 1.5], [3.5, 2.0, 1.5]]

    # Legacy reference
    legacy = pra.ShoeBox(
        [6.0, 5.0, 3.0], fs=fs, materials=pra.Material(0.3), max_order=2
    )
    legacy.add_source([1.0, 1.5, 1.2], signal=s0, delay=0.05)
    legacy.add_source([4.5, 3.5, 1.8], signal=s1, delay=0.0)
    legacy.add_microphone_array(np.array(mics).T)
    legacy_premix = legacy.simulate(return_premix=True)

    # New stateless API (delays supplied at render time)
    res = compute_rir(geo, srcs, mics, fs=fs, ism=ISMConfig(max_order=2))
    details = res.render([s0, s1], delays=[0.05, 0.0], return_details=True)
    mixed, premix = details.mix, details.premix
    assert details.noise is None
    np.testing.assert_array_equal(details.clean_mix, mixed)

    np.testing.assert_allclose(premix, legacy_premix, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(mixed, legacy.mic_array.signals, rtol=1e-6, atol=1e-7)

    # Modular Noise + deterministic seed
    noisy_a = res.render([s0, s1], noise=pra.WhiteNoise(snr=15.0, ref_mic=0), seed=77)
    noisy_b = res.render([s0, s1], noise=pra.WhiteNoise(snr=15.0, ref_mic=0), seed=77)
    np.testing.assert_array_equal(noisy_a, noisy_b)

    # Custom mixing via decoupled convolve() -> custom mix -> add_noise()
    pm_direct = res.convolve([s0, s1], delays=[0.05, 0.0])
    custom_mix = np.sum(pm_direct, axis=0) * 2.0
    np.testing.assert_allclose(custom_mix, mixed * 2.0)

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

    # 2D ShoeBox is rejected and unextruded footprints reject to_geometry
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.ShoeBox([5.0, 4.0], fs=16000)

    unextruded = pra.Room.from_corners(
        np.array([[0.0, 5.0, 5.0, 0.0], [0.0, 0.0, 4.0, 4.0]]), fs=16000
    )
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        unextruded.to_geometry()


def test_reflex_vertex_footprint_volume_and_normals():
    # CCW L-shape starting right before the reflex vertex (2, 2); true area = 14, volume = 42
    corners_reflex = np.array(
        [[5.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 0.0], [5.0, 0.0]]
    )
    geo = RoomGeometry.from_floorplan(
        corners_reflex, height=3.0, materials=pra.Material(0.2)
    )
    assert np.isclose(geo.volume, 42.0)

    # CW footprint with per-wall materials should keep same volume & valid normals
    side_mats = [pra.Material(0.1 * (i + 1)) for i in range(len(corners_reflex))]
    geo_cw = RoomGeometry.from_floorplan(
        corners_reflex[::-1], height=3.0, materials=side_mats
    )
    assert np.isclose(geo_cw.volume, 42.0)

    # Reject non-positive z in v_vec and non-finite coordinates
    with pytest.raises(ValueError, match="v_vec"):
        RoomGeometry.from_floorplan(corners_reflex, height=3.0, v_vec=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="v_vec"):
        RoomGeometry.from_floorplan(corners_reflex, height=3.0, v_vec=[0.0, 0.0, -1.0])
    bad = corners_reflex.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        RoomGeometry.from_floorplan(bad, height=3.0)


def test_contains_borders_non_shoebox_and_anechoic_nan():
    # Non-shoebox general room from footprint and from mesh
    corners = np.array(
        [[0.0, 0.0], [5.0, 0.0], [5.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]]
    )
    geo = RoomGeometry.from_floorplan(corners, height=3.0)

    border_pts = [
        [0.0, 1.0, 1.5],  # wall face interior
        [2.5, 0.0, 0.0],  # wall edge
        [0.0, 0.0, 0.0],  # convex vertex
        [2.0, 2.0, 1.5],  # reflex edge
        [2.0, 2.0, 3.0],  # reflex vertex
        [1.0, 1.0, 3.0],  # ceiling face
    ]
    for pt in border_pts:
        assert geo.is_inside(pt, include_borders=True), f"Expected inside border: {pt}"
        assert not geo.is_inside(
            pt, include_borders=False
        ), f"Expected outside border: {pt}"

    assert geo.is_inside([1.0, 1.0, 1.5], include_borders=False)
    assert not geo.is_inside([3.5, 3.5, 1.5], include_borders=True)
    assert not geo.is_inside([np.nan, 1.0, 1.0], include_borders=True)

    # Mesh cube border check
    verts, faces = _cube_mesh(4.0, 3.0, 2.0)
    geo_mesh = RoomGeometry.from_mesh(verts, faces)
    assert geo_mesh.is_inside([0.0, 1.5, 1.0], include_borders=True)
    assert not geo_mesh.is_inside([0.0, 1.5, 1.0], include_borders=False)
    assert geo_mesh.is_inside([4.0, 3.0, 2.0], include_borders=True)
    assert not geo_mesh.is_inside([4.0, 3.0, 2.0], include_borders=False)

    # Anechoic rejects NaN/Inf points in is_inside
    ane = AnechoicGeometry()
    assert not ane.is_inside([np.nan, 0.0, 0.0])
    assert not ane.is_inside([np.inf, 0.0, 0.0])
    np.testing.assert_array_equal(
        ane.is_inside([[1.0, 2.0, 3.0], [np.nan, 0.0, 0.0]]), [True, False]
    )


def test_medium_single_element_air_absorption_and_validation():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.2))
    med = Medium(air_absorption=[0.005])
    sim = Simulator(geo, fs=16000, medium=med, ism=ISMConfig(max_order=1))
    assert sim.air_absorption.shape == (sim.octave_bands.n_bands,)
    np.testing.assert_allclose(sim.air_absorption, 0.005)

    # rt60_theory(per_band=True) must not raise IndexError and must match expected formula
    t60_bands = geo.rt60_theory("sabine", medium=med, per_band=True, fs=16000)
    assert t60_bands.shape == (sim.octave_bands.n_bands,)
    assert np.allclose(t60_bands, t60_bands[0])
    assert np.isfinite(geo.rt60_theory("sabine", medium=med, fs=16000))

    # Extreme negative temperature producing non-positive speed of sound is rejected
    with pytest.raises(ValueError, match="speed of sound"):
        Medium(temperature=-1000.0)


def test_dataclass_equality_and_hashing():
    s1 = Source([1.0, 2.0, 3.0], name="s")
    s2 = Source([1.0, 2.0, 3.0], name="s")
    s3 = Source([1.0, 2.0, 3.5], name="s")
    assert s1 == s2
    assert s1 != s3
    assert hash(s1) == hash(s2)

    m1 = Microphone([4.0, 5.0, 1.5], name="m")
    m2 = Microphone([4.0, 5.0, 1.5], name="m")
    assert m1 == m2
    assert hash(m1) == hash(m2)

    med1 = Medium(air_absorption=[0.001, 0.002])
    med2 = Medium(air_absorption=[0.001, 0.002])
    med3 = Medium(air_absorption=False)
    assert med1 == med2
    assert med1 != med3
    assert hash(med1) == hash(med2)

    cfg1 = RIRConfig()
    cfg2 = RIRConfig()
    assert cfg1 == cfg2
    assert hash(cfg1) == hash(cfg2)

    # RIRResult & ISMPaths equality must not raise ValueError on array comparison
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3))
    r1 = compute_rir(
        geo,
        [1.0, 1.0, 1.0],
        [3.0, 2.0, 1.5],
        fs=8000,
        ism=ISMConfig(max_order=1),
        return_paths=True,
    )
    r2 = compute_rir(
        geo,
        [1.0, 1.0, 1.0],
        [3.0, 2.0, 1.5],
        fs=8000,
        ism=ISMConfig(max_order=1),
        return_paths=True,
    )
    assert r1 == r2
    assert r1.ism_paths == r2.ism_paths


def test_render_silent_sources_and_validation():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3))
    res = compute_rir(
        geo,
        [[1.0, 1.5, 1.2], [4.5, 3.5, 1.8]],
        [[2.5, 2.5, 1.5], [3.5, 2.0, 1.5]],
        fs=8000,
        ism=ISMConfig(max_order=1),
    )
    rng = np.random.default_rng(1)
    sig = rng.standard_normal(1000)

    # Silent source (None) with SNR noise must NOT produce NaN
    mixed = res.render([sig, None], noise=pra.WhiteNoise(snr=10.0, ref_mic=0), seed=5)
    assert np.all(np.isfinite(mixed))

    # All-silent sources with SNR noise raises clear ValueError
    with pytest.raises(ValueError, match="zero-energy"):
        res.render(
            [None, np.zeros(100)], noise=pra.WhiteNoise(snr=10.0, ref_mic=0), seed=5
        )

    # Invalid delays and ref_mic rejected
    with pytest.raises(ValueError, match="delays"):
        res.render([sig, sig], delays=[-0.1, 0.0])
    with pytest.raises(ValueError, match="ref_mic"):
        pra.WhiteNoise(snr=10.0, ref_mic=-1)
    with pytest.raises(ValueError, match="rms"):
        pra.WhiteNoise(rms=-1.0)


def test_multiband_concurrent_thread_safety_and_single_bvh():
    geo = RoomGeometry.from_floorplan(
        [[0.0, 0.0], [0.0, 5.0], [3.0, 5.0], [3.0, 2.5], [6.0, 2.5], [6.0, 0.0]],
        height=3.0,
        materials=pra.Material("hard_surface", 0.15),
    )
    med = Medium(temperature=20.0, humidity=50.0, air_absorption=True)
    sim = Simulator(
        geo,
        fs=16000,
        medium=med,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=800, time_thres=0.6),
        num_threads=2,
    )
    jobs = [
        ([1.0 + 0.1 * i, 1.0, 1.5], [[1.5, 4.0, 1.5], [5.0, 1.0, 1.5]], 2000 + i)
        for i in range(6)
    ]

    seq = [sim.compute_rir(s, m, seed=sd) for s, m, sd in jobs]
    # Source validation must reuse sim._cpp_geometry and NOT trigger a second BVH build on geo
    assert geo._query_cpp_geo is None

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        par = list(
            pool.map(lambda job: sim.compute_rir(job[0], job[1], seed=job[2]), jobs)
        )
    for a, b in zip(seq, par):
        assert a == b


def test_config_and_cpp_edge_cases():
    # RIRConfig rejects even frac_delay_length and non-finite floats
    with pytest.raises(ValueError, match="odd"):
        RIRConfig(frac_delay_length=80)
    with pytest.raises(ValueError, match="finite"):
        RIRConfig(hpf_fc=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        RayTracingConfig(time_thres=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        ISMConfig(max_rand_disp=float("nan"))

    # Mismatched transducer types raise clear TypeError
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.3, 0.1))
    with pytest.raises(TypeError, match="Microphone"):
        compute_rir(geo, Microphone([1.0, 1.0, 1.0]), [2.0, 2.0, 1.5])
    with pytest.raises(TypeError, match="Source"):
        compute_rir(geo, [1.0, 1.0, 1.0], Source([2.0, 2.0, 1.5]))

    # Outside microphone is zeroed in both ISM and RT (including ShoeBox!)
    res_out = compute_rir(
        geo,
        [2.0, 2.0, 1.5],
        [[3.0, 2.0, 1.5], [10.0, 10.0, 10.0]],
        fs=8000,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=500, time_thres=0.5),
        seed=9,
        return_components=True,
    )
    assert res_out.ism_rirs.shape == res_out.rirs.shape
    assert res_out.rt_rirs.shape == res_out.rirs.shape
    assert np.all(res_out.rirs[1, 0] == 0.0)
    assert np.any(res_out.rirs[0, 0] != 0.0)

    # Short all-zero RT-only RIR with small fdl and HPF enabled must not crash sosfiltfilt
    res_short = compute_rir(
        geo,
        [2.0, 2.0, 1.5],
        [[10.0, 10.0, 10.0]],
        fs=8000,
        ism=None,
        rt=RayTracingConfig(n_rays=100, time_thres=0.5),
        rir=RIRConfig(frac_delay_length=11, hpf_enable=True),
        seed=1,
    )
    assert np.all(res_short.rirs == 0.0)

    # Coincident source == mic in RT-only mode must remain finite (no 1/0 = inf)
    res_coinc = compute_rir(
        geo,
        [2.0, 2.0, 1.5],
        [[2.0, 2.0, 1.5]],
        fs=8000,
        ism=None,
        rt=RayTracingConfig(n_rays=500, time_thres=0.5),
        seed=2,
    )
    assert np.all(np.isfinite(res_coinc.rirs))

    # Direct C++ RTParams invalid values throw ValueError (no UB / crash)
    cpp_geo = geo.compile()
    mic_spec = [pra.libroom.MicSpec3D(np.array([3.0, 2.0, 1.5], dtype=np.float32))]
    for bad_params in [
        pra.libroom.RTParams(343.0, 1e-7, -1.0, 0.5, 0.004, True, 1),
        pra.libroom.RTParams(343.0, 1e-7, float("nan"), 0.5, 0.004, True, 1),
        pra.libroom.RTParams(343.0, 1e-7, 1.0, 0.0, 0.004, True, 1),
        pra.libroom.RTParams(float("nan"), 1e-7, 1.0, 0.5, 0.004, True, 1),
    ]:
        with pytest.raises(ValueError):
            cpp_geo.ray_tracing(
                np.array([1.0, 1.0, 1.0], dtype=np.float32),
                mic_spec,
                100,
                bad_params,
                1,
                0,
            )

    # n_rays=0 and empty mics return cleanly
    rt_empty = cpp_geo.ray_tracing(
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
        [],
        0,
        pra.libroom.RTParams(),
        0,
        0,
    )
    assert rt_empty.band_histograms == []
    assert rt_empty.dir_histograms == []


def test_room_to_simulator_rt_44100_and_inward_mesh():
    # Verify hist_bin_size doesn't suffer double-floor sample loss at fs=44100
    sb = pra.ShoeBox(
        [6.0, 5.0, 3.0],
        fs=44100,
        materials=pra.Material(0.25, 0.15),
        max_order=1,
        ray_tracing=True,
    )
    sb.set_ray_tracing(n_rays=200, hist_bin_size=29 / 44100.0)
    sim = sb.to_simulator()
    assert sim._rt_hist_bin_size_samples == sb.rt_args["hist_bin_size_samples"]

    # Inward-wound mesh rejected by default validation, auto-fixed when requested,
    # and rejected by Simulator (both ISM and RT) when validation is bypassed.
    verts, faces = _cube_mesh(4.0, 3.0, 2.0)
    inward_faces = faces[:, ::-1]
    with pytest.raises(ValueError, match="outward|volume"):
        RoomGeometry.from_mesh(verts, inward_faces)
    geo_fixed = RoomGeometry.from_mesh(verts, inward_faces, auto_orient=True)
    assert np.isclose(geo_fixed.volume, 24.0)
    geo_inward = RoomGeometry.from_mesh(verts, inward_faces, validate=False)
    assert geo_inward.volume < 0.0
    with pytest.raises(ValueError, match="volume"):
        Simulator(geo_inward, fs=16000, rt=RayTracingConfig(n_rays=100))
    with pytest.raises(ValueError, match="volume"):
        Simulator(geo_inward, fs=16000, ism=ISMConfig(max_order=1))

    # Convexity flag: ShoeBox & cube mesh are convex; L-shape is non-convex;
    # direct C++ libroom.Geometry(walls) defaults safely to is_convex=False.
    geo_cube = RoomGeometry.from_mesh(verts, faces)
    assert geo_cube.is_convex
    assert geo_cube.compile().is_convex
    assert ShoeBoxGeometry([4.0, 3.0, 2.0]).is_convex
    assert ShoeBoxGeometry([4.0, 3.0, 2.0]).compile().is_convex
    geo_l = RoomGeometry.from_floorplan(
        [[0.0, 0.0], [5.0, 0.0], [5.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]],
        height=3.0,
    )
    assert not geo_l.is_convex
    assert not geo_l.compile().is_convex
    raw_cpp = pra.libroom.Geometry(geo_l.compile().walls)
    assert not raw_cpp.is_convex


def test_fractional_fs_and_seed_types():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material("hard_surface", 0.15))
    fs_frac = 16000.5
    med = Medium(temperature=20.0, humidity=50.0, air_absorption=True)

    sim = Simulator(
        geo,
        fs=fs_frac,
        medium=med,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=400, time_thres=0.5),
    )
    assert sim.fs == fs_frac

    ss = np.random.SeedSequence(1234)
    res_a = sim.compute_rir([1.5, 2.0, 1.2], [[4.0, 3.0, 1.5]], seed=ss)
    res_b = sim.compute_rir(
        [1.5, 2.0, 1.2], [[4.0, 3.0, 1.5]], seed=np.random.default_rng(ss)
    )
    assert res_a.fs == fs_frac
    assert res_a == res_b
    assert np.all(np.isfinite(res_a.rirs))
    assert np.any(res_a.rirs != 0.0)

    # Render works cleanly with fractional fs
    dry = np.random.default_rng(0).standard_normal(1000)
    out = res_a.render(dry, delays=[0.01], seed=np.random.SeedSequence(9))
    assert np.all(np.isfinite(out))

    # Reject non-finite / non-positive / bool fs
    for bad_fs in (0, -8000, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fs"):
            Simulator(geo, fs=bad_fs)
    with pytest.raises(TypeError, match="fs"):
        Simulator(geo, fs=True)


@pytest.mark.parametrize("n_rays", [1, 63, 64, 65, 129, 5000])
def test_dynamic_chunked_rt_bit_exact_across_thread_counts_and_sizes(n_rays):
    """Dynamic deterministic chunking must be bit-for-bit identical across thread counts."""
    mat = pra.Material(
        energy_absorption={
            "coeffs": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000],
        },
        scattering=0.25,
    )
    geo = RoomGeometry.from_floorplan(
        [[0.0, 0.0], [0.0, 5.0], [3.0, 5.0], [3.0, 2.5], [6.0, 2.5], [6.0, 0.0]],
        height=3.0,
        materials=mat,
    )
    src = Source(
        [1.5, 1.5, 1.5],
        directivity=pra.directivities.Cardioid(
            orientation=pra.directivities.DirectionVector(
                azimuth=45, colatitude=90, degrees=True
            )
        ),
    )
    mics = [
        Microphone([1.5, 4.0, 1.5]),
        Microphone(
            [4.5, 1.2, 1.5],
            directivity=pra.directivities.Cardioid(
                orientation=pra.directivities.DirectionVector(
                    azimuth=180, colatitude=90, degrees=True
                )
            ),
        ),
    ]

    ref = compute_rir(
        geo,
        sources=src,
        mics=mics,
        fs=16000,
        ism=None,
        rt=RayTracingConfig(n_rays=n_rays, receiver_radius=0.5, time_thres=0.5),
        num_threads=1,
        seed=2026,
    )
    for nt in (2, 4, 8):
        cur = compute_rir(
            geo,
            sources=src,
            mics=mics,
            fs=16000,
            ism=None,
            rt=RayTracingConfig(n_rays=n_rays, receiver_radius=0.5, time_thres=0.5),
            num_threads=nt,
            seed=2026,
        )
        np.testing.assert_array_equal(cur.rirs, ref.rirs)
        np.testing.assert_array_equal(cur.lengths, ref.lengths)


def test_dynamic_chunked_rt_sliding_window_and_concurrent_oversubscription():
    """Exercise sliding-window (>64 chunks) and nested ThreadPoolExecutor oversubscription."""
    geo = ShoeBoxGeometry([8.0, 6.0, 3.0], materials=pra.Material(0.2, 0.2))
    # 6000 rays -> 94 chunks (> 64-chunk window for 2-4 workers)
    sim_1t = Simulator(
        geo,
        fs=16000,
        ism=None,
        rt=RayTracingConfig(n_rays=6000, receiver_radius=0.5, time_thres=0.8),
        num_threads=1,
    )
    sim_4t = Simulator(
        geo,
        fs=16000,
        ism=None,
        rt=RayTracingConfig(n_rays=6000, receiver_radius=0.5, time_thres=0.8),
        num_threads=4,
    )

    jobs = [
        ([1.5 + 0.3 * i, 1.5, 1.5], [[6.0, 4.0, 1.5], [5.5, 2.0, 1.5]], 700 + i)
        for i in range(4)
    ]
    ref_results = [sim_1t.compute_rir(s, m, seed=sd) for s, m, sd in jobs]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        par_results = list(
            pool.map(lambda j: sim_4t.compute_rir(j[0], j[1], seed=j[2]), jobs)
        )

    for ref, par in zip(ref_results, par_results):
        np.testing.assert_array_equal(par.rirs, ref.rirs)
        np.testing.assert_array_equal(par.lengths, ref.lengths)

    # Low-level C++ Geometry.ray_tracing edge cases: num_threads=0, n_rays=0, n_mics=0
    cpp_geo = geo.compile()
    rt_params = pra.libroom.RTParams(
        sound_speed=343.0,
        energy_thres=1e-7,
        time_thres=0.5,
        receiver_radius=0.5,
        hist_bin_size=0.004,
    )
    mic_spec = [pra.libroom.MicSpec3D(np.array([6.0, 4.0, 1.5], dtype=np.float32))]
    src_pt = np.array([1.5, 1.5, 1.5], dtype=np.float32)

    rt_nt0 = cpp_geo.ray_tracing(src_pt, mic_spec, 400, rt_params, 0, 123)
    rt_nt1 = cpp_geo.ray_tracing(src_pt, mic_spec, 400, rt_params, 1, 123)
    assert np.any(rt_nt0.band_histograms[0] > 0.0)
    np.testing.assert_array_equal(rt_nt0.band_histograms[0], rt_nt1.band_histograms[0])
    np.testing.assert_array_equal(rt_nt0.dir_histograms[0], rt_nt1.dir_histograms[0])

    rt_zero_rays = cpp_geo.ray_tracing(src_pt, mic_spec, 0, rt_params, 4, 123)
    assert rt_zero_rays.band_histograms[0].shape[1] == 0
    assert rt_zero_rays.dir_histograms[0].shape[1] == 0

    rt_no_mics = cpp_geo.ray_tracing(src_pt, [], 200, rt_params, 4, 123)
    assert len(rt_no_mics.band_histograms) == 0
    assert len(rt_no_mics.dir_histograms) == 0
