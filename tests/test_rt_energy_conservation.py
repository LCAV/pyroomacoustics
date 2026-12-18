"""Regression tests for ray-tracing energy conservation (issue #507).

Verifies both the stateless ``Simulator`` / ``libroom.Geometry`` engine and
the legacy ``Room`` engine on:
1. Diffuse-field reverberant-to-direct energy ratio E_rev / E_dir across
   scattering coefficients s in {0.0, 0.5, 1.0} (no double-counting of
   scattered energy on receiver sphere hits).
2. Diffuse rain is not prematurely terminated by an absolute energy_thres
   (T30 at s = 1.0 and late-tail invariance with n_rays).
3. Frequency-dependent multiband scattering importance weighting
   (1 - s_band) / (1 - average_scatter) conserves energy in every band.
4. Mixed scattering / non-scattering walls reset specular_part cleanly.
5. RT tail RIR energy matches histogram energy at 16 kHz and 48 kHz without
   the lambda / (1 - exp(-lambda)) pulse-collision bias.
"""

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.simulation import (
    ISMConfig,
    Medium,
    Microphone,
    RayTracingConfig,
    ShoeBoxGeometry,
    Simulator,
    Source,
)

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


def _run_hist(materials, *, engine, seed, n_rays=20000, bs=0.001, time_thres=10.0):
    if engine == "geometry":
        geo = ShoeBoxGeometry(ROOM_DIM, materials=materials)
        octave_bands = (
            pra.acoustics.AntoniOctaveFilterBank(
                base_frequency=125.0, fs=16000, n_fft=512
            )
            if geo.is_multi_band
            else None
        )
        cpp = geo.compile(octave_bands=octave_bands)
        params = pra.libroom.RTParams(
            receiver_radius=RECEIVER_RADIUS,
            energy_thres=1e-7,
            time_thres=time_thres,
            hist_bin_size=bs,
            sound_speed=SPEED_OF_SOUND,
            is_hybrid_sim=False,
            ism_order=-1,
        )
        res = cpp.ray_tracing(
            np.array(SRC_POS, dtype=np.float32),
            [pra.libroom.MicSpec3D(np.array(MIC_POS, dtype=np.float32))],
            n_rays,
            params,
            4,
            seed,
        )
        return np.asarray(res.band_histograms[0])
    else:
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
            n_rays=n_rays,
            energy_thres=1e-7,
            time_thres=time_thres,
            hist_bin_size=bs,
        )
        room.add_source(SRC_POS)
        room.add_microphone(MIC_POS)
        room.ray_tracing()
        return np.asarray(room.rt_histograms[0][0][0])


@pytest.mark.parametrize("engine", ["geometry", "legacy"])
@pytest.mark.parametrize("scattering", [0.0, 0.5, 1.0])
def test_rt_diffuse_field_energy_no_double_counting(engine, scattering):
    """Pure RT E_rev / E_dir matches Eyring diffuse-field theory for all s."""
    bs = 0.001
    r = np.linalg.norm(np.subtract(SRC_POS, MIC_POS))
    mat = pra.Material(ALPHA, float(scattering))
    ratios = []
    for seed in (1, 2, 3):
        h = _run_hist(mat, engine=engine, seed=seed, bs=bs).sum(axis=0)
        t = (np.arange(len(h)) + 0.5) * bs
        direct_mask = t < (r + RECEIVER_RADIUS) / SPEED_OF_SOUND + bs
        ratios.append(h[~direct_mask].sum() / h[direct_mask].sum())

    measured_db = 10.0 * np.log10(np.mean(ratios))
    expected_db = _eyring_rev_to_dir_db()
    assert abs(measured_db - expected_db) < 0.35, (
        f"engine={engine}, s={scattering}: measured E_rev/E_dir = "
        f"{measured_db:.2f} dB, expected {expected_db:.2f} dB"
    )


@pytest.mark.parametrize("engine", ["geometry", "legacy"])
def test_rt_diffuse_rain_not_cut_by_absolute_threshold(engine):
    """At s=1.0 with default energy_thres=1e-7, T30 tracks Eyring and is invariant to n_rays."""
    mat = pra.Material(ALPHA, 1.0)
    if engine == "geometry":
        geo = ShoeBoxGeometry(ROOM_DIM, materials=mat)
        sim = Simulator(
            geo,
            fs=16000,
            medium=Medium(air_absorption=False),
            ism=None,
            rt=RayTracingConfig(
                receiver_radius=RECEIVER_RADIUS,
                n_rays=20000,
                energy_thres=1e-7,
                hist_bin_size=0.004,
            ),
            num_threads=4,
        )
        res = sim.compute_rir([Source(SRC_POS)], [Microphone(MIC_POS)], seed=1)
        t30 = float(res.measure_rt60(decay_db=30.0)[0, 0])
        t60_eyring = float(geo.rt60_theory("eyring"))
    else:
        pra.random.seed(1)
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
            hist_bin_size=0.004,
        )
        room.add_source(SRC_POS)
        room.add_microphone(MIC_POS)
        room.compute_rir()
        t30 = room.measure_rt60(decay_db=30.0)[0][0]
        t60_eyring = room.rt60_theory("eyring")

    assert (
        abs(t30 - t60_eyring) / t60_eyring < 0.15
    ), f"engine={engine}: s=1.0 T30={t30:.3f} s diverged from Eyring {t60_eyring:.3f} s"

    # Late diffuse-rain energy (250-450 ms) must not vanish when n_rays increases 10x
    late_energies = []
    for n_rays in (5000, 50000):
        hist = _run_hist(mat, engine=engine, seed=7, n_rays=n_rays, bs=0.004).sum(
            axis=0
        )
        late_energies.append(hist[62:112].sum())

    assert late_energies[1] > 0.0
    ratio_db = 10.0 * np.log10(late_energies[1] / late_energies[0])
    assert (
        abs(ratio_db) < 0.5
    ), f"engine={engine}: late diffuse rain changed by {ratio_db:+.2f} dB at 10x n_rays"


@pytest.mark.parametrize("engine", ["geometry", "legacy"])
def test_rt_multiband_frequency_dependent_scattering_conservation(engine):
    """Multiband importance weighting conserves energy independently in every band."""
    bs = 0.001
    r = np.linalg.norm(np.subtract(SRC_POS, MIC_POS))
    center_freqs = [125, 250, 500, 1000, 2000, 4000, 8000]
    scatter_coeffs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    mat = pra.Material(
        energy_absorption={"coeffs": [ALPHA] * 7, "center_freqs": center_freqs},
        scattering={"coeffs": scatter_coeffs, "center_freqs": center_freqs},
    )

    per_band_ratios = []
    for seed in (1, 2, 3):
        h_bands = _run_hist(mat, engine=engine, seed=seed, bs=bs)
        t = (np.arange(h_bands.shape[1]) + 0.5) * bs
        direct_mask = t < (r + RECEIVER_RADIUS) / SPEED_OF_SOUND + bs
        per_band_ratios.append(
            h_bands[:, ~direct_mask].sum(axis=1) / h_bands[:, direct_mask].sum(axis=1)
        )

    measured_db = 10.0 * np.log10(np.mean(per_band_ratios, axis=0))
    expected_db = _eyring_rev_to_dir_db()
    for b, (s_val, m_db) in enumerate(zip(scatter_coeffs, measured_db)):
        assert abs(m_db - expected_db) < 0.6, (
            f"engine={engine}, band {b} (s={s_val}): measured {m_db:.2f} dB "
            f"vs expected {expected_db:.2f} dB"
        )


@pytest.mark.parametrize("engine", ["geometry", "legacy"])
def test_rt_mixed_scattering_and_specular_walls(engine):
    """Mixing s=1.0 and s=0.0 walls resets specular_part on specular walls."""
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
        h = _run_hist(materials, engine=engine, seed=seed, bs=bs).sum(axis=0)
        t = (np.arange(len(h)) + 0.5) * bs
        direct_mask = t < (r + RECEIVER_RADIUS) / SPEED_OF_SOUND + bs
        ratios.append(h[~direct_mask].sum() / h[direct_mask].sum())

    measured_db = 10.0 * np.log10(np.mean(ratios))
    expected_db = _eyring_rev_to_dir_db()
    assert (
        abs(measured_db - expected_db) < 0.5
    ), f"engine={engine}: measured {measured_db:.2f} dB vs expected {expected_db:.2f} dB"


@pytest.mark.parametrize("fs", [16000, 48000])
def test_rt_tail_energy_matches_histogram_at_all_sample_rates(fs):
    """RT RIR tail energy matches histogram energy without pulse-collision bias."""
    ratios = []
    kb = int(0.004 * fs)
    offset = pra.constants.get("frac_delay_length") // 2
    a, b = 12, 87  # ~50-350 ms window
    for seed in (1, 2, 3):
        geo = ShoeBoxGeometry(ROOM_DIM, materials=pra.Material(ALPHA, 0.0))
        sim = Simulator(
            geo,
            fs=fs,
            medium=Medium(air_absorption=False),
            ism=ISMConfig(max_order=3),
            rt=RayTracingConfig(
                receiver_radius=RECEIVER_RADIUS,
                n_rays=10000,
                energy_thres=1e-7,
                hist_bin_size=0.004,
            ),
            num_threads=4,
        )
        out = sim.compute_rir(
            [Source(SRC_POS)],
            [Microphone(MIC_POS)],
            seed=seed,
            return_components=True,
        )
        h = out.rt_rirs[0, 0]
        rt_res = sim._cpp_geometry.ray_tracing(
            np.array(SRC_POS, dtype=np.float32),
            [pra.libroom.MicSpec3D(np.array(MIC_POS, dtype=np.float32))],
            10000,
            sim._rt_params,
            4,
            seed,
        )
        hist = np.asarray(rt_res.band_histograms[0]).sum(axis=0)
        ratios.append(
            np.sum(h[offset + a * kb : offset + b * kb] ** 2) / hist[a:b].sum()
        )

    err_db = 10.0 * np.log10(np.mean(ratios))
    assert (
        abs(err_db) < 0.35
    ), f"fs={fs} Hz: RT tail / histogram = {err_db:+.2f} dB (expected ~0 dB)"
