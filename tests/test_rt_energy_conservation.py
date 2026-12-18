"""Regression tests for ray-tracing energy conservation (issue #507).

Verifies:
1. Diffuse-field reverberant-to-direct energy ratio E_rev / E_dir across
   scattering coefficients s in {0.0, 0.5, 1.0} (no double-counting of
   scattered energy on receiver sphere hits).
2. Diffuse rain is not prematurely terminated by an absolute energy_thres
   (T30 at s = 1.0, late-tail invariance with n_rays, and direct scat_ray check).
3. Frequency-dependent multiband scattering importance weighting
   (1 - s_band) / (1 - average_scatter) conserves energy in every band,
   including extreme [0, 1, ..., 1] and all-1.0 cases.
4. Mixed scattering / non-scattering walls, non-convex rooms, and hybrid mode.
5. Numerical stability of p_hit / p_hit_equal at extreme r / R (no NaN/inf).
6. RT tail RIR energy matches histogram energy at 16 kHz and 48 kHz (and
   directional_sequence for n_dirs > 1, n_taps > 1) without pulse-collision bias.
"""

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.simulation.rt import directional_sequence, poisson_sequence

ROOM_DIM = [5.0, 4.0, 3.0]
SRC_POS = [1.2, 1.1, 1.4]
MIC_POS = [3.6, 2.7, 1.3]
ALPHA = 0.2
RECEIVER_RADIUS = 0.5
SPEED_OF_SOUND = 343.0


def _eyring_rev_to_dir_db(room_dim=ROOM_DIM, src=SRC_POS, mic=MIC_POS, alpha=ALPHA):
    r = np.linalg.norm(np.subtract(src, mic))
    lx, ly, lz = room_dim
    surface = 2.0 * (lx * ly + lx * lz + ly * lz)
    ratio = 16.0 * np.pi * (r**2) * (1.0 - alpha) / (surface * (-np.log(1.0 - alpha)))
    return 10.0 * np.log10(ratio)


@pytest.mark.parametrize("scattering", [0.0, 0.5, 1.0])
def test_rt_diffuse_field_energy_no_double_counting(scattering):
    """Pure RT E_rev / E_dir matches Eyring diffuse-field theory for all s."""
    bs = 0.001
    r = np.linalg.norm(np.subtract(SRC_POS, MIC_POS))
    # s == 0.0 ray tracing is fully deterministic (1 seed is sufficient)
    seeds = (1,) if scattering == 0.0 else (1, 2, 3)
    ratios = []
    for seed in seeds:
        pra.random.seed(seed)
        room = pra.ShoeBox(
            ROOM_DIM,
            fs=16000,
            materials=pra.Material(ALPHA, float(scattering)),
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(
            receiver_radius=RECEIVER_RADIUS,
            n_rays=20000,
            energy_thres=1e-7,
            hist_bin_size=bs,
        )
        room.add_source(SRC_POS)
        room.add_microphone(MIC_POS)
        room.ray_tracing()

        h = np.asarray(room.rt_histograms[0][0][0]).sum(axis=0)
        t = (np.arange(len(h)) + 0.5) * bs
        direct_mask = t < r / SPEED_OF_SOUND + bs
        ratios.append(h[~direct_mask].sum() / h[direct_mask].sum())

    measured_db = 10.0 * np.log10(np.mean(ratios))
    expected_db = _eyring_rev_to_dir_db()
    assert abs(measured_db - expected_db) < 0.35, (
        f"s={scattering}: measured E_rev/E_dir = {measured_db:.2f} dB, "
        f"expected {expected_db:.2f} dB"
    )


def test_rt_diffuse_rain_not_cut_by_absolute_threshold():
    """At s=1.0 with default energy_thres=1e-7, T30 tracks Eyring and is invariant to n_rays."""
    pra.random.seed(1)
    room = pra.ShoeBox(
        ROOM_DIM,
        fs=16000,
        materials=pra.Material(ALPHA, 1.0),
        max_order=-1,
        ray_tracing=True,
        air_absorption=False,
    )
    room.set_ray_tracing(
        receiver_radius=RECEIVER_RADIUS,
        n_rays=20000,
        energy_thres=1e-7,
        hist_bin_size=0.004,
    )
    room.add_source(SRC_POS)
    room.add_microphone(MIC_POS)
    room.compute_rir()

    t30 = room.measure_rt60(decay_db=30.0)[0][0]
    t60_eyring = room.rt60_theory("eyring")
    assert (
        abs(t30 - t60_eyring) / t60_eyring < 0.15
    ), f"s=1.0 T30={t30:.3f} s diverged from Eyring {t60_eyring:.3f} s"

    # Late diffuse-rain energy (250-450 ms) must not vanish when n_rays increases 10x
    late_energies = []
    for n_rays in (5000, 50000):
        pra.random.seed(7)
        rm = pra.ShoeBox(
            ROOM_DIM,
            fs=16000,
            materials=pra.Material(ALPHA, 1.0),
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        rm.set_ray_tracing(
            receiver_radius=RECEIVER_RADIUS,
            n_rays=n_rays,
            energy_thres=1e-7,
            hist_bin_size=0.004,
        )
        rm.add_source(SRC_POS)
        rm.add_microphone(MIC_POS)
        rm.ray_tracing()
        hist = np.asarray(rm.rt_histograms[0][0][0]).sum(axis=0)
        # bins 62..112 correspond to ~250-450 ms
        late_energies.append(hist[62:112].sum())

    assert late_energies[1] > 0.0
    ratio_db = 10.0 * np.log10(late_energies[1] / late_energies[0])
    assert (
        abs(ratio_db) < 0.5
    ), f"Late diffuse rain changed by {ratio_db:+.2f} dB at 10x n_rays"

    # Direct scat_ray check: tiny positive energy below energy_thres still logs,
    # while zero travel distance returns False without producing inf/NaN.
    rm_direct = pra.ShoeBox(
        ROOM_DIM,
        fs=16000,
        materials=pra.Material(ALPHA, 0.5),
        max_order=-1,
        ray_tracing=True,
    )
    rm_direct.set_ray_tracing(
        receiver_radius=RECEIVER_RADIUS, n_rays=100, energy_thres=1e-3
    )
    rm_direct.add_microphone(MIC_POS)
    cpp_rm = rm_direct.room_engine
    w0 = cpp_rm.get_wall(0)
    assert cpp_rm.scat_ray(
        np.array([1e-12], dtype=np.float32),
        w0,
        np.array([2.0, 2.0, 1.5], dtype=np.float32),
        np.array([0.0, 2.0, 1.5], dtype=np.float32),
        2.0,
    )
    assert not cpp_rm.scat_ray(
        np.array([1.0], dtype=np.float32),
        w0,
        np.array([2.0, 2.0, 1.5], dtype=np.float32),
        np.array(MIC_POS, dtype=np.float32),
        0.0,
    )


@pytest.mark.parametrize(
    "scatter_coeffs",
    [
        [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ],
    ids=["gradient", "all_one", "extreme_asymmetric"],
)
def test_rt_multiband_frequency_dependent_scattering_conservation(scatter_coeffs):
    """Multiband importance weighting conserves energy independently in every band."""
    bs = 0.001
    r = np.linalg.norm(np.subtract(SRC_POS, MIC_POS))
    center_freqs = [125, 250, 500, 1000, 2000, 4000, 8000]
    mat = pra.Material(
        energy_absorption={"coeffs": [ALPHA] * 7, "center_freqs": center_freqs},
        scattering={"coeffs": scatter_coeffs, "center_freqs": center_freqs},
    )

    per_band_ratios = []
    for seed in (1, 2, 3):
        pra.random.seed(seed)
        room = pra.ShoeBox(
            ROOM_DIM,
            fs=16000,
            materials=mat,
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(
            receiver_radius=RECEIVER_RADIUS,
            n_rays=20000,
            energy_thres=1e-7,
            hist_bin_size=bs,
        )
        room.add_source(SRC_POS)
        room.add_microphone(MIC_POS)
        room.ray_tracing()

        h_bands = np.asarray(room.rt_histograms[0][0][0])  # (n_bands, n_bins)
        assert np.all(np.isfinite(h_bands))
        t = (np.arange(h_bands.shape[1]) + 0.5) * bs
        direct_mask = t < r / SPEED_OF_SOUND + bs
        per_band_ratios.append(
            h_bands[:, ~direct_mask].sum(axis=1) / h_bands[:, direct_mask].sum(axis=1)
        )

    measured_db = 10.0 * np.log10(np.mean(per_band_ratios, axis=0))
    expected_db = _eyring_rev_to_dir_db()
    tol_db = 0.8 if scatter_coeffs == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] else 0.6
    for b, (s_val, m_db) in enumerate(zip(scatter_coeffs, measured_db)):
        assert (
            abs(m_db - expected_db) < tol_db
        ), f"Band {b} (s={s_val}): measured {m_db:.2f} dB vs expected {expected_db:.2f} dB"


def test_rt_mixed_walls_nonconvex_hybrid_and_extreme_distance_stability():
    """Cover mixed s=0/1 walls, non-convex room, hybrid mode, and tiny receiver_radius stability."""
    bs = 0.001
    r = np.linalg.norm(np.subtract(SRC_POS, MIC_POS))
    materials = {
        "east": pra.Material(ALPHA, 0.0),
        "west": pra.Material(ALPHA, 0.0),
        "north": pra.Material(ALPHA, 0.0),
        "south": pra.Material(ALPHA, 0.0),
        "ceiling": pra.Material(ALPHA, 1.0),
        "floor": pra.Material(ALPHA, 1.0),
    }

    ratios = []
    for seed in (1, 2, 3):
        pra.random.seed(seed)
        room = pra.ShoeBox(
            ROOM_DIM,
            fs=16000,
            materials=materials,
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(
            receiver_radius=RECEIVER_RADIUS,
            n_rays=20000,
            energy_thres=1e-7,
            hist_bin_size=bs,
        )
        room.add_source(SRC_POS)
        room.add_microphone(MIC_POS)
        room.ray_tracing()

        h = np.asarray(room.rt_histograms[0][0][0]).sum(axis=0)
        t = (np.arange(len(h)) + 0.5) * bs
        direct_mask = t < r / SPEED_OF_SOUND + bs
        ratios.append(h[~direct_mask].sum() / h[direct_mask].sum())

    measured_db = 10.0 * np.log10(np.mean(ratios))
    expected_db = _eyring_rev_to_dir_db()
    assert (
        abs(measured_db - expected_db) < 0.5
    ), f"Mixed walls: measured {measured_db:.2f} dB vs expected {expected_db:.2f} dB"

    # Non-convex L-shaped 3D room (BVH path) with s=0.5 & s=1.0 should conserve energy
    corners = np.array([[0, 6, 6, 3, 3, 0], [0, 0, 3, 3, 6, 6]], dtype=np.float64)
    l_energies = []
    for s in (0.0, 0.5, 1.0):
        pra.random.seed(11)
        rm = pra.Room.from_corners(
            corners,
            fs=16000,
            materials=pra.Material(ALPHA, s),
            max_order=-1,
            ray_tracing=True,
            air_absorption=False,
        )
        rm.extrude(3.0, materials=pra.Material(ALPHA, s))
        rm.set_ray_tracing(
            receiver_radius=RECEIVER_RADIUS,
            n_rays=10000,
            energy_thres=1e-7,
            hist_bin_size=0.004,
        )
        rm.add_source([1.5, 1.5, 1.5])
        rm.add_microphone([1.5, 4.5, 1.5])
        rm.ray_tracing()
        hist = np.asarray(rm.rt_histograms[0][0][0]).sum(axis=0)
        assert np.all(np.isfinite(hist))
        l_energies.append(hist.sum())
    assert abs(10.0 * np.log10(l_energies[1] / l_energies[0])) < 0.6
    assert abs(10.0 * np.log10(l_energies[2] / l_energies[0])) < 0.6

    # Hybrid mode (max_order=2, s=0.5) produces finite RIR with accurate T30
    pra.random.seed(5)
    rm_hyb = pra.ShoeBox(
        ROOM_DIM,
        fs=16000,
        materials=pra.Material(ALPHA, 0.5),
        max_order=2,
        ray_tracing=True,
        air_absorption=False,
    )
    rm_hyb.set_ray_tracing(
        receiver_radius=RECEIVER_RADIUS, n_rays=10000, energy_thres=1e-7
    )
    rm_hyb.add_source(SRC_POS)
    rm_hyb.add_microphone(MIC_POS)
    rm_hyb.compute_rir()
    t30_hyb = rm_hyb.measure_rt60(decay_db=30.0)[0][0]
    t60_ey = rm_hyb.rt60_theory("eyring")
    assert abs(t30_hyb - t60_ey) / t60_ey < 0.15

    # Extreme r / R stability: tiny receiver_radius with multiband s=[0, 1] must never produce NaN/inf
    center_freqs = [125, 250, 500, 1000, 2000, 4000, 8000]
    mat_tiny = pra.Material(
        energy_absorption={"coeffs": [0.01] * 7, "center_freqs": center_freqs},
        scattering={
            "coeffs": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            "center_freqs": center_freqs,
        },
    )
    pra.random.seed(1)
    rm_tiny = pra.ShoeBox(
        ROOM_DIM,
        fs=16000,
        materials=mat_tiny,
        max_order=-1,
        ray_tracing=True,
        air_absorption=False,
    )
    rm_tiny.set_ray_tracing(
        receiver_radius=1e-4, n_rays=200, energy_thres=0.0, time_thres=20.0
    )
    rm_tiny.add_source(SRC_POS)
    rm_tiny.add_microphone(MIC_POS)
    rm_tiny.ray_tracing()
    hist_tiny = np.asarray(rm_tiny.rt_histograms[0][0][0])
    assert np.all(np.isfinite(hist_tiny)) and np.any(hist_tiny > 0.0)


@pytest.mark.parametrize("fs", [16000, 48000])
def test_rt_tail_energy_matches_histogram_at_all_sample_rates(fs):
    """RT RIR tail energy matches histogram energy without pulse-collision bias."""
    ratios = []
    kb = int(round(0.004 * fs))
    offset = pra.constants.get("frac_delay_length") // 2
    a, b = 15, 87  # 60-350 ms window (well past 3rd-order ISM at ~47 ms)
    for seed in (1, 2, 3):
        pra.random.seed(seed)
        room = pra.ShoeBox(
            ROOM_DIM,
            fs=fs,
            materials=pra.Material(ALPHA, 0.0),
            max_order=3,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(
            receiver_radius=RECEIVER_RADIUS,
            n_rays=10000,
            energy_thres=1e-7,
            hist_bin_size=0.004,
        )
        room.add_source(SRC_POS)
        room.add_microphone(MIC_POS)
        room.compute_rir()

        h = room.rir[0][0]
        hist = np.asarray(room.rt_histograms[0][0][0]).sum(axis=0)
        ratios.append(
            np.sum(h[offset + a * kb : offset + b * kb] ** 2) / hist[a:b].sum()
        )

    err_db = 10.0 * np.log10(np.mean(ratios))
    assert (
        abs(err_db) < 0.35
    ), f"fs={fs} Hz: RT tail / histogram = {err_db:+.2f} dB (expected ~0 dB)"


def test_directional_sequence_multidir_multitap_unit_energy_per_bin():
    """directional_sequence preserves unit energy per histogram bin for n_dirs > 1, n_taps > 1."""
    pra.random.seed(123)
    fs = 16000
    hist_bin_size = 0.004
    t0, times = poisson_sequence(60.0, 0.5, SPEED_OF_SOUND, max_rate=10000)
    # 8 unit-energy impulse responses of length 16
    rng = np.random.default_rng(9)
    resp = rng.standard_normal((8, 16))
    resp /= np.linalg.norm(resp, axis=1, keepdims=True)
    hist = np.ones((8, 150), dtype=np.float64)

    seq = directional_sequence(t0, times, resp, hist, hist_bin_size, fs)
    kb = int(round(hist_bin_size * fs))
    # Saturated interior window (150-450 ms) should average ~1.0 energy per bin
    i0, i1 = int(0.15 * fs), int(0.45 * fs)
    n_bins = (i1 - i0) // kb
    bin_energies = (seq[i0 : i0 + n_bins * kb].reshape(n_bins, kb) ** 2).sum(axis=1)
    err_db = 10.0 * np.log10(np.mean(bin_energies))
    assert abs(err_db) < 0.35, f"Multi-dir/tap unit bin energy error: {err_db:+.2f} dB"
