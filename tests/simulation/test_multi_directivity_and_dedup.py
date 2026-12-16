"""Tests for multi-directivity transducers, co-located deduplication, and fast RT CDF sampling."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pyroomacoustics as pra
from pyroomacoustics.directivities import (
    Cardioid,
    DirectionVector,
    FigureEight,
    HyperCardioid,
    MeasuredDirectivity,
    Omnidirectional,
    Rotation3D,
)
from pyroomacoustics.simulation import (
    DiffuseNoise,
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    RIRResult,
    RoomGeometry,
    ShoeBoxGeometry,
    Simulator,
    Source,
    compute_rir,
    plot_scene,
)
from pyroomacoustics.simulation.rt import directional_sequence


def _make_synthetic_measured_directivity(
    n_dirs=32, n_taps=128, fs=16000, scale=1.0, seed=0
):
    """Build an in-memory MeasuredDirectivity without external SOFA files."""
    rng = np.random.default_rng(seed)
    pts = pra.doa.fibonacci_spherical_sampling(n_dirs)  # (3, n_dirs)
    az = np.arctan2(pts[1], pts[0])
    co = np.arccos(np.clip(pts[2], -1.0, 1.0))
    irs = scale * rng.standard_normal((n_dirs, n_taps)).astype(np.float64)
    grid = pra.doa.GridSphere(spherical_points=np.vstack((az, co)))
    orientation = Rotation3D([0.0, 0.0], "yz", degrees=True)
    return MeasuredDirectivity(
        orientation=orientation,
        grid=grid,
        impulse_responses=irs,
        fs=fs,
    )


def test_transducer_multi_directivity_validation_and_properties():
    d1 = Cardioid(orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True))
    d2 = FigureEight(
        orientation=DirectionVector(azimuth=90, colatitude=90, degrees=True)
    )

    for cls in (Source, Microphone):
        # Single / None stay backwards-compatible
        t_omni = cls([1.0, 2.0, 1.5])
        assert t_omni.directivity is None
        assert t_omni.n_channels == 1
        assert t_omni.directivities == (None,)

        t_single = cls([1.0, 2.0, 1.5], directivity=d1)
        assert t_single.directivity is d1
        assert t_single.n_channels == 1
        assert t_single.directivities == (d1,)

        # Sequence (including mixed None + Directivity for FOA B-format)
        t_multi = cls([1.0, 2.0, 1.5], directivity=[None, d1, d2])
        assert isinstance(t_multi.directivity, tuple)
        assert t_multi.n_channels == 3
        assert t_multi.directivities == (None, d1, d2)
        assert t_multi == cls([1.0, 2.0, 1.5], directivity=(None, d1, d2))

        # Validation errors
        with pytest.raises(ValueError, match="cannot be empty"):
            cls([1.0, 2.0, 1.5], directivity=[])
        with pytest.raises(TypeError):
            cls([1.0, 2.0, 1.5], directivity="cardioid")
        with pytest.raises(TypeError):
            cls([1.0, 2.0, 1.5], directivity=[d1, 123])


def test_rir_result_channel_counts_and_slicing():
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3, 0.15))
    d1 = Cardioid(orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True))
    d2 = Cardioid(orientation=DirectionVector(azimuth=180, colatitude=90, degrees=True))
    fx = FigureEight(
        orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True)
    )
    fy = FigureEight(
        orientation=DirectionVector(azimuth=90, colatitude=90, degrees=True)
    )
    fz = FigureEight(orientation=DirectionVector(azimuth=0, colatitude=0, degrees=True))

    sources = [
        Source([1.5, 1.5, 1.5]),
        Source([2.0, 3.5, 1.5], directivity=[d1, d2]),
    ]
    mics = [
        Microphone([4.5, 1.5, 1.5]),
        Microphone([4.5, 2.5, 1.5], directivity=[d1, d2]),
        Microphone([4.5, 3.5, 1.5], directivity=[None, fx, fy, fz]),
    ]

    res = compute_rir(
        geo,
        sources=sources,
        mics=mics,
        fs=16000,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=800, time_thres=0.4),
        seed=7,
    )

    assert res.rirs.shape[:2] == (7, 3)
    assert res.n_mics == 7
    assert res.n_sources == 3
    assert res.mic_channel_counts == (1, 2, 4)
    assert res.source_channel_counts == (1, 2)
    assert res.has_directional_mics is True
    assert res.mic_positions.shape == (7, 3)

    assert res.mic_rirs(0).shape == (1, 3, res.n_samples)
    assert res.mic_rirs(1).shape == (2, 3, res.n_samples)
    assert res.mic_rirs(2).shape == (4, 3, res.n_samples)
    np.testing.assert_array_equal(res.mic_rirs(1), res.rirs[1:3, :, :])
    np.testing.assert_array_equal(res.mic_rirs(2), res.rirs[3:7, :, :])

    assert res.source_rirs(0).shape == (7, 1, res.n_samples)
    assert res.source_rirs(1).shape == (7, 2, res.n_samples)
    np.testing.assert_array_equal(res.source_rirs(1), res.rirs[:, 1:3, :])

    # Render works transparently on the 3-source-channel, 7-mic-channel result
    rng = np.random.default_rng(0)
    sigs = [rng.standard_normal(512) for _ in range(3)]
    mix = res.render(sigs)
    assert mix.shape[0] == 7
    assert np.all(np.isfinite(mix))

    with pytest.raises(IndexError):
        res.mic_rirs(3)
    with pytest.raises(IndexError):
        res.source_rirs(2)

    # Validation on direct RIRResult construction
    with pytest.raises(ValueError, match="mic_channel_counts"):
        RIRResult(
            rirs=res.rirs,
            lengths=res.lengths,
            fs=res.fs,
            mic_channel_counts=(2, 2),
        )
    with pytest.raises(ValueError, match="source_channel_counts"):
        RIRResult(
            rirs=res.rirs,
            lengths=res.lengths,
            fs=res.fs,
            source_channel_counts=(0, 3),
        )


@pytest.mark.parametrize(
    "ism_cfg,rt_cfg",
    [
        (ISMConfig(max_order=2, use_rand_ism=True), None),
        (None, RayTracingConfig(n_rays=1000, time_thres=0.5)),
        (ISMConfig(max_order=2), RayTracingConfig(n_rays=1000, time_thres=0.5)),
    ],
)
def test_multi_directivity_matches_separate_colocated_transducers(ism_cfg, rt_cfg):
    """Multi-directivity Microphone/Source must match separate co-located transducers bit-for-bit."""
    geo = RoomGeometry.from_floorplan(
        [[0.0, 0.0], [0.0, 5.0], [3.0, 5.0], [3.0, 2.5], [6.0, 2.5], [6.0, 0.0]],
        height=3.0,
        materials=pra.Material(0.25, 0.2),
    )
    d_l = Cardioid(orientation=DirectionVector(azimuth=90, colatitude=90, degrees=True))
    d_r = HyperCardioid(
        orientation=DirectionVector(azimuth=-90, colatitude=90, degrees=True)
    )
    s_1 = Cardioid(orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True))
    s_2 = FigureEight(
        orientation=DirectionVector(azimuth=45, colatitude=90, degrees=True)
    )

    sim = Simulator(geo, fs=16000, ism=ism_cfg, rt=rt_cfg, num_threads=2)

    res_multi = sim.compute_rir(
        sources=Source([1.5, 1.5, 1.5], directivity=[s_1, s_2]),
        mics=Microphone([4.5, 1.2, 1.5], directivity=[d_l, d_r]),
        seed=123,
        return_components=True,
    )
    res_sep = sim.compute_rir(
        sources=[
            Source([1.5, 1.5, 1.5], directivity=s_1),
            Source([1.5, 1.5, 1.5], directivity=s_2),
        ],
        mics=[
            Microphone([4.5, 1.2, 1.5], directivity=d_l),
            Microphone([4.5, 1.2, 1.5], directivity=d_r),
        ],
        seed=123,
        return_components=True,
    )

    np.testing.assert_array_equal(res_multi.rirs, res_sep.rirs)
    np.testing.assert_array_equal(res_multi.lengths, res_sep.lengths)
    if ism_cfg is not None:
        np.testing.assert_array_equal(res_multi.ism_rirs, res_sep.ism_rirs)
    if rt_cfg is not None:
        np.testing.assert_array_equal(res_multi.rt_rirs, res_sep.rt_rirs)
    assert res_multi.mic_channel_counts == (2,)
    assert res_sep.mic_channel_counts == (1, 1)
    assert res_multi.source_channel_counts == (2,)
    assert res_sep.source_channel_counts == (1, 1)


def test_colocated_rt_preserves_spatial_coherence_and_foa_energy():
    """Co-located receivers must share stochastic RT draws for physical IACC & Ambisonics."""
    geo = ShoeBoxGeometry([7.0, 5.5, 3.2], materials=pra.Material(0.2, 0.25))
    sim = Simulator(
        geo,
        fs=16000,
        ism=None,
        rt=RayTracingConfig(n_rays=4000, receiver_radius=0.5, time_thres=0.8),
        num_threads=2,
    )

    # 1. Identical co-located Cardioids -> exact bit-for-bit equality
    d = Cardioid(orientation=DirectionVector(azimuth=30, colatitude=90, degrees=True))
    res_same = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([5.0, 3.8, 1.6], directivity=[d, d]),
        seed=42,
    )
    assert np.any(res_same.rirs != 0.0)
    np.testing.assert_array_equal(res_same.rirs[0, 0], res_same.rirs[1, 0])

    # 2. Opposite co-located FigureEights (+x vs -x) -> exact negation (corr = -1)
    fx_pos = FigureEight(
        orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True)
    )
    fx_neg = FigureEight(
        orientation=DirectionVector(azimuth=180, colatitude=90, degrees=True)
    )
    res_opp = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([5.0, 3.8, 1.6], directivity=[fx_pos, fx_neg]),
        seed=42,
    )
    np.testing.assert_allclose(res_opp.rirs[0, 0], -res_opp.rirs[1, 0], atol=1e-12)

    # 3. FOA B-format [None (W), X, Y, Z] + Cardioid (+x):
    #    - E[X^2 + Y^2 + Z^2] == E[W^2] for unit-norm DOAs
    #    - Cardioid(+x) == 0.5 * W + 0.5 * X identically when sharing RT draws
    #    - Merged W energy matches standalone omni Microphone energy
    fy = FigureEight(
        orientation=DirectionVector(azimuth=90, colatitude=90, degrees=True)
    )
    fz = FigureEight(orientation=DirectionVector(azimuth=0, colatitude=0, degrees=True))
    card_x = Cardioid(
        orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True)
    )
    res_foa = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([5.0, 3.8, 1.6], directivity=[None, fx_pos, fy, fz, card_x]),
        seed=42,
    )
    e_w = float(np.sum(res_foa.rirs[0, 0] ** 2))
    e_xyz = float(np.sum(res_foa.rirs[1:4, 0] ** 2))
    assert e_w > 0.0
    assert abs(e_xyz / e_w - 1.0) < 0.1
    np.testing.assert_allclose(
        res_foa.rirs[4, 0],
        0.5 * (res_foa.rirs[0, 0] + res_foa.rirs[1, 0]),
        atol=1e-12,
    )

    res_omni_only = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([5.0, 3.8, 1.6]),
        seed=42,
    )
    e_omni = float(np.sum(res_omni_only.rirs[0, 0] ** 2))
    assert abs(e_w / e_omni - 1.0) < 0.15


def test_colocated_measured_directivities_same_and_different_grids():
    """Co-located MeasuredDirectivity channels deduplicate when sharing a grid and separate otherwise."""
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.25, 0.2))
    sim = Simulator(
        geo,
        fs=16000,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=1500, receiver_radius=0.5, time_thres=0.5),
        num_threads=2,
    )

    # Same 32-point direction grid (like binaural Left & Right HRTFs from one SOFA file)
    md_l = _make_synthetic_measured_directivity(
        n_dirs=32, n_taps=128, scale=1.0, seed=1
    )
    md_r = _make_synthetic_measured_directivity(
        n_dirs=32, n_taps=128, scale=-1.0, seed=1
    )
    res_bin = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([4.5, 3.5, 1.5], directivity=[md_l, md_r]),
        seed=11,
    )
    assert res_bin.rirs.shape[:2] == (2, 1)
    # Opposite-sign HRTFs on the same grid with shared RT draws must be exact negatives!
    np.testing.assert_allclose(res_bin.rirs[0, 0], -res_bin.rirs[1, 0], atol=1e-10)

    # Different direction grids at the same position (32 vs 48 dirs) must both work cleanly
    md_other = _make_synthetic_measured_directivity(
        n_dirs=48, n_taps=128, scale=1.0, seed=2
    )
    res_diff = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([4.5, 3.5, 1.5], directivity=[md_l, md_other]),
        seed=11,
    )
    assert res_diff.rirs.shape[:2] == (2, 1)
    assert np.all(np.isfinite(res_diff.rirs))
    assert np.any(res_diff.rirs[0, 0] != 0.0)
    assert np.any(res_diff.rirs[1, 0] != 0.0)


def test_multi_directivity_ism_paths_outside_mic_and_plotting():
    """return_paths, outside-room co-located mics, and plot_scene work with multi-directivity."""
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3, 0.15))
    d1 = Cardioid(orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True))
    d2 = Cardioid(orientation=DirectionVector(azimuth=180, colatitude=90, degrees=True))

    sources = [Source([1.5, 1.5, 1.5], directivity=[d1, d2])]
    mics = [
        Microphone([4.5, 3.5, 1.5], directivity=[d1, d2]),
        Microphone([10.0, 10.0, 1.5], directivity=[None, d1]),  # outside room
    ]

    res = compute_rir(
        geo,
        sources=sources,
        mics=mics,
        fs=16000,
        ism=ISMConfig(max_order=2),
        rt=RayTracingConfig(n_rays=500, time_thres=0.4),
        return_paths=True,
        seed=5,
    )
    assert res.rirs.shape[:2] == (4, 2)
    assert res.ism_paths is not None and len(res.ism_paths) == 2
    assert res.ism_paths[0].n_mics == 4
    # Reconstruct paths for both co-located inside channels
    p0 = res.ism_paths[0].reconstruct_paths(mic=0, max_order=1)
    p1 = res.ism_paths[0].reconstruct_paths(mic=1, max_order=1)
    assert len(p0) > 0 and len(p0) == len(p1)
    # Outside-room co-located channels are identically zero
    assert np.all(res.rirs[2:, :, :] == 0.0)

    # Plotting 3D and top views with multi-directivity transducers must succeed
    fig3d, _ = plot_scene(
        geo, sources=sources, mics=mics[:1], result=res, img_order=1, view="3d"
    )
    fig2d, _ = plot_scene(
        geo, sources=sources, mics=mics[:1], result=res, img_order=1, view="top"
    )
    plt.close(fig3d)
    plt.close(fig2d)


@pytest.mark.parametrize("unsorted", [False, True])
def test_directional_sequence_searchsorted_matches_reference(unsorted):
    """Fast per-bin searchsorted CDF sampling must match brute-force z > cdf bit-for-bit."""
    rng_data = np.random.default_rng(123)
    n_dirs, n_bins = 64, 25
    hist = rng_data.uniform(0.0, 1.0, size=(n_dirs, n_bins))
    # Include empty bins to exercise uniform fallback
    hist[:, 3] = 0.0
    hist[:, 10] = 0.0

    t0 = 0.01
    hist_bin_size = 0.004
    fs = 16000
    times = np.sort(t0 + rng_data.uniform(0.0, n_bins * hist_bin_size, size=400))
    if unsorted:
        times = times.copy()
        rng_data.shuffle(times)

    response = rng_data.standard_normal((n_dirs, 1))

    # Run our implementation
    seq_fast = directional_sequence(
        t0,
        times,
        response,
        hist,
        hist_bin_size,
        fs,
        rng=np.random.default_rng(999),
        num_threads=1,
    )

    # Brute-force reference with identical RNG draws
    rng_ref = np.random.default_rng(999)
    from pyroomacoustics.simulation.rt import binary_sequence, seq_rolling_power

    seq_bp = binary_sequence(times, fs, rng=rng_ref)
    hbss_local = max(1, int(round(hist_bin_size * fs)))
    seq_power = seq_rolling_power(seq_bp, hbss_local, filter_length_mult=2)
    nonzero = seq_power > 1e-10
    seq_power_norm = np.where(nonzero, 1.0 / np.where(nonzero, seq_power, 1.0), 0.0)
    indices = (times * fs).astype(np.int64)
    bins = np.clip(
        np.floor((times - t0) / hist_bin_size).astype(np.int64), 0, n_bins - 1
    )
    cumul_hist = np.cumsum(hist, axis=0)
    cumul_uniform = np.cumsum(np.ones((n_dirs, 1)), axis=0)
    mask = cumul_hist[[-1], :] > 1e-10
    denom = np.where(mask, cumul_hist[[-1], :], cumul_uniform[[-1], :])
    cdf = np.where(mask, cumul_hist, cumul_uniform) / denom
    z = rng_ref.uniform(size=bins.shape[0])
    r_ind = np.minimum(np.sum(z[None, :] > cdf[:, bins], axis=0), n_dirs - 1)
    signs = 2.0 * rng_ref.integers(0, 2, size=len(indices)) - 1.0
    scale = signs * np.sqrt(seq_power_norm[indices])
    seq_ref = np.zeros(int(np.max(indices)) + 2, dtype=np.float64)
    np.add.at(seq_ref, indices, scale * response[r_ind, 0])

    # C++ directional_delay_sum may use hardware FMA (<= 1 ULP diff vs mul + add)
    np.testing.assert_allclose(seq_fast, seq_ref, rtol=1e-14, atol=1e-14)


def test_review_edge_cases_validation_dedup_sources_hoa_and_plateaus():
    """Cover strict channel-count typing, identical source RT dedup, HOA plotting, and CDF plateaus."""
    import copy
    import pickle

    from pyroomacoustics.directivities import RealSphericalHarmonicsDirectivity

    # 1. Strict channel count type validation (reject bool, float, str, bytes, bytearray)
    rirs = np.zeros((2, 2, 16), dtype=np.float64)
    lengths = np.full((2, 2), 16, dtype=np.int64)
    for bad in ([True, True], [1.0, 1.0], "11", b"\x01\x01", bytearray(b"\x01\x01")):
        with pytest.raises(TypeError):
            RIRResult(rirs=rirs, lengths=lengths, fs=16000, mic_channel_counts=bad)
        with pytest.raises(TypeError):
            RIRResult(rirs=rirs, lengths=lengths, fs=16000, source_channel_counts=bad)

    with pytest.raises(TypeError):
        Microphone([1.0, 2.0, 3.0], directivity=bytearray(b""))

    # 2. Identical co-located sources share Stage 3 RT synthesis (bit-for-bit equal RIRs)
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.25, 0.2))
    d_src = Cardioid(
        orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True)
    )
    res_dup_src = compute_rir(
        geo,
        sources=Source([1.5, 1.5, 1.5], directivity=[d_src, d_src]),
        mics=[4.5, 3.5, 1.5],
        fs=16000,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=800, time_thres=0.4),
        seed=99,
    )
    assert np.any(res_dup_src.rirs != 0.0)
    np.testing.assert_array_equal(res_dup_src.rirs[:, 0, :], res_dup_src.rirs[:, 1, :])

    # Pickle / deepcopy round-trip preserves channel counts and equality
    assert pickle.loads(pickle.dumps(res_dup_src)) == res_dup_src
    assert copy.deepcopy(res_dup_src) == res_dup_src

    # 3. RealSphericalHarmonicsDirectivity (HOA) in Simulator and plot_scene (no AttributeError)
    sh_0 = RealSphericalHarmonicsDirectivity(m=0, n=0)
    sh_1 = RealSphericalHarmonicsDirectivity(m=1, n=1)
    hoa_mic = Microphone([4.5, 3.5, 1.5], directivity=[sh_0, sh_1])
    assert isinstance(hash(hoa_mic), int)

    srcs_multi = [
        Source([1.5, 1.5, 1.5], directivity=[d_src, d_src]),
        Source([2.0, 3.5, 1.5]),
    ]
    res_hoa = compute_rir(
        geo,
        sources=srcs_multi,
        mics=[hoa_mic, Microphone([4.0, 2.0, 1.5])],
        fs=16000,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=500, time_thres=0.3),
        return_paths=True,
        seed=17,
    )
    assert res_hoa.rirs.shape[:2] == (3, 3)
    assert res_hoa.mic_channel_counts == (2, 1)
    assert res_hoa.source_channel_counts == (2, 1)
    fig, _ = plot_scene(
        geo,
        sources=srcs_multi,
        mics=[hoa_mic],
        result=res_hoa,
        img_order=1,
        view="3d",
    )
    plt.close(fig)
    fig_top, _ = plot_scene(
        geo,
        sources=srcs_multi,
        mics=[hoa_mic],
        result=res_hoa,
        img_order=1,
        view="top",
    )
    plt.close(fig_top)

    # 4. AnechoicGeometry + multi-directivity + return_paths
    res_an = compute_rir(
        pra.AnechoicGeometry(),
        sources=Source([1.0, 0.0, 0.0], directivity=[None, d_src]),
        mics=Microphone([3.0, 0.0, 0.0], directivity=[None, d_src]),
        fs=16000,
        return_paths=True,
    )
    assert res_an.rirs.shape[:2] == (2, 2)
    assert len(res_an.ism_paths) == 2

    # 5. directional_sequence with interior zero-probability CDF plateaus and n_taps > 1:
    #    poison zero-probability rows with 1e6 and verify exact match to brute-force z > cdf
    rng_data = np.random.default_rng(7)
    n_dirs, n_bins, n_taps = 16, 10, 8
    hist = rng_data.uniform(0.0, 1.0, size=(n_dirs, n_bins))
    hist[3:10, :] = 0.0  # interior zero plateau
    t0, hist_bin_size, fs = 0.01, 0.004, 16000
    times = np.sort(t0 + rng_data.uniform(0.0, n_bins * hist_bin_size, size=100))
    resp_ir = rng_data.standard_normal((n_dirs, n_taps))
    resp_ir[3:10, :] = 1e6  # must never be sampled
    seq_ir = directional_sequence(
        t0,
        times,
        resp_ir,
        hist,
        hist_bin_size,
        fs,
        rng=np.random.default_rng(5),
        num_threads=1,
    )

    from pyroomacoustics import libroom
    from pyroomacoustics.simulation.rt import binary_sequence, seq_rolling_power

    rng_ref = np.random.default_rng(5)
    seq_bp = binary_sequence(times, fs, rng=rng_ref)
    hbss_local = max(1, int(round(hist_bin_size * fs)))
    seq_power = seq_rolling_power(seq_bp, hbss_local, filter_length_mult=2)
    nonzero = seq_power > 1e-10
    seq_power_norm = np.where(nonzero, 1.0 / np.where(nonzero, seq_power, 1.0), 0.0)
    indices = (times * fs).astype(np.int64)
    bins = np.clip(
        np.floor((times - t0) / hist_bin_size).astype(np.int64), 0, n_bins - 1
    )
    cumul_hist = np.cumsum(hist, axis=0)
    cdf = cumul_hist / cumul_hist[[-1], :]
    z = rng_ref.uniform(size=bins.shape[0])
    r_ind = np.minimum(np.sum(z[None, :] > cdf[:, bins], axis=0), n_dirs - 1)
    assert not np.any((r_ind >= 3) & (r_ind < 10))
    signs = 2.0 * rng_ref.integers(0, 2, size=len(indices)) - 1.0
    scale = signs * np.sqrt(seq_power_norm[indices])
    seq_ref = np.zeros(int(np.max(indices)) + n_taps + 1, dtype=np.float64)
    weighted_irs = np.ascontiguousarray(
        resp_ir[r_ind, :] * scale[:, None], dtype=np.float64
    )
    libroom.delay_sum(
        weighted_irs,
        indices.astype(np.int32),
        seq_ref,
        1,
    )
    # C++ directional_delay_sum may use hardware FMA (<= 1 ULP diff vs mul + add)
    np.testing.assert_allclose(seq_ir, seq_ref, rtol=1e-14, atol=1e-14)
    assert np.max(np.abs(seq_ir)) < 1e3


def test_omnidirectional_gain_and_colocated_merge():
    """Omnidirectional(gain=g) uses 1-bin omni RT standalone and merges cleanly when co-located."""
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.25, 0.2))
    sim = Simulator(
        geo,
        fs=16000,
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=1000, receiver_radius=0.5, time_thres=0.4),
        num_threads=2,
    )

    # 1. Standalone Omnidirectional(gain=2.0) matches 2.0 * None (1-bin omni parity)
    omni_2 = Omnidirectional(gain=2.0)
    res_none = sim.compute_rir([1.5, 1.5, 1.5], Microphone([4.5, 3.5, 1.5]), seed=33)
    res_omni2 = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([4.5, 3.5, 1.5], directivity=omni_2),
        seed=33,
    )
    assert np.any(res_none.rirs != 0.0)
    np.testing.assert_allclose(res_omni2.rirs, 2.0 * res_none.rirs, atol=1e-12)

    # 2. Co-located [Omnidirectional(gain=2.0), md_l] merges into md_l's grid with exact 2x gain
    md_l = _make_synthetic_measured_directivity(
        n_dirs=32, n_taps=128, scale=1.0, seed=1
    )
    md_r = _make_synthetic_measured_directivity(
        n_dirs=32, n_taps=128, scale=-1.0, seed=1
    )
    res_none_md = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([4.5, 3.5, 1.5], directivity=[None, md_l]),
        seed=33,
    )
    res_omni2_md = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([4.5, 3.5, 1.5], directivity=[omni_2, md_l]),
        seed=33,
    )
    np.testing.assert_allclose(
        res_omni2_md.rirs[0, 0], 2.0 * res_none_md.rirs[0, 0], atol=1e-12
    )
    np.testing.assert_array_equal(res_omni2_md.rirs[1, 0], res_none_md.rirs[1, 0])

    # 3. [None, md_l, md_r]: omni merged into binaural measured grid preserves exact L/R negation
    res_omni_bin = sim.compute_rir(
        [1.5, 1.5, 1.5],
        Microphone([4.5, 3.5, 1.5], directivity=[None, md_l, md_r]),
        seed=33,
    )
    assert res_omni_bin.rirs.shape[:2] == (3, 1)
    assert np.any(res_omni_bin.rirs[0, 0] != 0.0)
    np.testing.assert_allclose(
        res_omni_bin.rirs[1, 0], -res_omni_bin.rirs[2, 0], atol=1e-10
    )


def test_multiband_air_abs_interleaved_mics_diffuse_noise_and_empty_result():
    """Cover multiband + air absorption RT groups, interleaved mics, DiffuseNoise, and edge RIRResult."""
    mat = pra.Material(
        {
            "coeffs": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        },
        scattering=0.2,
    )
    geo = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=mat)
    fx_pos = FigureEight(
        orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True)
    )
    fx_neg = FigureEight(
        orientation=DirectionVector(azimuth=180, colatitude=90, degrees=True)
    )
    d_src = Cardioid(
        orientation=DirectionVector(azimuth=0, colatitude=90, degrees=True)
    )

    # 1. Multiband + Medium(air_absorption=True) + return_components with identical co-located sources
    sim = Simulator(
        geo,
        fs=16000,
        medium=Medium(air_absorption=True),
        ism=ISMConfig(max_order=1),
        rt=RayTracingConfig(n_rays=800, receiver_radius=0.5, time_thres=0.4),
        num_threads=2,
    )
    res_mb = sim.compute_rir(
        sources=Source([1.5, 1.5, 1.5], directivity=[d_src, d_src]),
        mics=Microphone([4.5, 3.5, 1.5], directivity=[None, fx_pos, fx_neg]),
        seed=51,
        return_components=True,
    )
    assert np.all(np.isfinite(res_mb.rirs))
    assert np.any(res_mb.rt_rirs != 0.0)
    # Co-located opposite FigureEights stay exact negatives through multiband + air absorption
    np.testing.assert_allclose(res_mb.rt_rirs[1, 0], -res_mb.rt_rirs[2, 0], atol=1e-12)
    # Identical co-located sources have identical ISM and RT components
    np.testing.assert_array_equal(res_mb.ism_rirs[:, 0, :], res_mb.ism_rirs[:, 1, :])
    np.testing.assert_array_equal(res_mb.rt_rirs[:, 0, :], res_mb.rt_rirs[:, 1, :])

    # 2. Interleaved co-located mics [Mic(A, fx_pos), Mic(B, None), Mic(A, fx_neg)]
    #    still share RT draws at A and map back to original channel order
    res_interleaved = sim.compute_rir(
        sources=[1.5, 1.5, 1.5],
        mics=[
            Microphone([4.5, 3.5, 1.5], directivity=fx_pos),
            Microphone([2.5, 3.5, 1.5]),
            Microphone([4.5, 3.5, 1.5], directivity=fx_neg),
        ],
        seed=51,
        return_components=True,
    )
    assert res_interleaved.rirs.shape[:2] == (3, 1)
    assert res_interleaved.mic_channel_counts == (1, 1, 1)
    np.testing.assert_allclose(
        res_interleaved.rt_rirs[0, 0], -res_interleaved.rt_rirs[2, 0], atol=1e-12
    )

    # 3. DiffuseNoise accepts multi-channel all-omni mics and rejects directional multi-channel mics
    geo_sb = ShoeBoxGeometry([6.0, 5.0, 3.0], materials=pra.Material(0.3))
    res_omni_multi = compute_rir(
        geo_sb,
        sources=[1.5, 1.5, 1.5],
        mics=[
            Microphone([4.0, 3.0, 1.5], directivity=[None, Omnidirectional(gain=1.0)]),
            Microphone([4.2, 3.0, 1.5]),
        ],
        fs=16000,
        ism=ISMConfig(max_order=1),
    )
    assert res_omni_multi.has_directional_mics is False
    sig = np.random.default_rng(0).standard_normal(512)
    noisy = res_omni_multi.render([sig], noise=DiffuseNoise(snr=10.0), seed=0)
    assert noisy.shape[0] == 3 and np.all(np.isfinite(noisy))

    res_dir_multi = compute_rir(
        geo_sb,
        sources=[1.5, 1.5, 1.5],
        mics=[
            Microphone([4.0, 3.0, 1.5], directivity=[None, fx_pos]),
            Microphone([4.2, 3.0, 1.5]),
        ],
        fs=16000,
        ism=ISMConfig(max_order=1),
    )
    assert res_dir_multi.has_directional_mics is True
    with pytest.raises(ValueError, match="directional"):
        res_dir_multi.render([sig], noise=DiffuseNoise(snr=10.0), seed=0)

    # 4. RIRResult edge cases: n_mics == 0 and negative channel counts
    empty_res = RIRResult(
        rirs=np.zeros((0, 1, 8), dtype=np.float64),
        lengths=np.zeros((0, 1), dtype=np.int64),
        fs=16000,
        mic_channel_counts=(),
    )
    assert empty_res.n_mics == 0
    assert empty_res.mic_channel_counts == ()

    with pytest.raises(ValueError, match="mic_channel_counts"):
        RIRResult(
            rirs=np.zeros((3, 1, 8), dtype=np.float64),
            lengths=np.full((3, 1), 8, dtype=np.int64),
            fs=16000,
            mic_channel_counts=(-1, 4),
        )
