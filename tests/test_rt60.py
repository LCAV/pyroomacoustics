import numpy as np

import pyroomacoustics as pra

eps = 1e-6
room_dim = [10, 7.5, 3.5]  # meters
fs = 16000

V = np.prod(room_dim)
S = 2 * (
    room_dim[0] * room_dim[1] + room_dim[1] * room_dim[2] + room_dim[2] * room_dim[0]
)


def test_rt60_theory_single_band():
    # The desired reverberation time and dimensions of the room
    rt60_tgt = 0.3  # seconds

    # We invert Sabine's formula to obtain the parameters for the ISM simulator
    e_absorption, max_order = pra.inverse_sabine(rt60_tgt, room_dim)

    # Create the room
    room = pra.ShoeBox(
        room_dim, fs=fs, materials=pra.Material(e_absorption), max_order=max_order
    )

    rt60_sabine = pra.rt60_sabine(S, V, e_absorption, 0.0, room.c)
    assert (rt60_sabine - room.rt60_theory(formula="sabine")) < eps

    rt60_eyring = pra.rt60_eyring(S, V, e_absorption, 0.0, room.c)
    assert (rt60_eyring - room.rt60_theory(formula="eyring")) < eps


def test_rt60_eyring_air_absorption():
    S, V, a, c = 94.0, 60.0, 0.2, 343.0
    for m in [0.005, 0.05, 0.1]:
        expected = 24 * np.log(10) * V / (c * (-S * np.log(1 - a) + 4 * m * V))
        assert abs(pra.rt60_eyring(S, V, a, m, c) - expected) < eps
        assert pra.rt60_eyring(S, V, a, m, c) < pra.rt60_eyring(S, V, a, 0.0, c)


def test_rt60_theory_multi_band():
    # Create the room
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material("curtains_cotton_0.5"),
    )

    for formula in ("sabine", "eyring"):
        rt60_bands = room.rt60_theory(formula=formula, per_band=True)
        rt60_broad = room.rt60_theory(formula=formula)
        assert rt60_bands.shape == (room.octave_bands.n_bands,)
        assert np.all(rt60_bands > 0.0)
        assert float(np.min(rt60_bands)) <= rt60_broad <= float(np.max(rt60_bands))


def test_rt60_theory_non_uniform_walls():
    """Eyring should use area-weighted average absorption, not per-wall Millington-Sette."""
    mats = {
        "east": pra.Material(0.1),
        "west": pra.Material(0.2),
        "north": pra.Material(0.3),
        "south": pra.Material(0.4),
        "floor": pra.Material(0.5),
        "ceiling": pra.Material(1.0),  # 100% absorbing wall must not zero out Eyring
    }
    room = pra.ShoeBox(room_dim, fs=fs, materials=mats)
    S_total = sum(w.area() for w in room.walls)
    a_avg = sum(w.area() * w.absorption[0] for w in room.walls) / S_total

    expected_sab = pra.rt60_sabine(S_total, room.volume, a_avg, 0.0, room.c)
    expected_eyr = pra.rt60_eyring(S_total, room.volume, a_avg, 0.0, room.c)

    assert np.isclose(room.rt60_theory("sabine"), expected_sab, rtol=1e-12)
    assert np.isclose(room.rt60_theory("eyring"), expected_eyr, rtol=1e-12)
    assert room.rt60_theory("eyring") > 0.0


def test_rt60_theory_air_absorption_and_wall_count_invariance():
    """Air absorption must not be multiplied by len(walls) and must work with single-band walls."""
    mat_single = pra.Material(0.1)
    mat_multi = pra.Material(
        energy_absorption={
            "coeffs": [0.1] * 7,
            "center_freqs": 125 * 2 ** np.arange(7),
        }
    )

    room_single = pra.ShoeBox(
        [10.0, 10.0, 5.0], fs=fs, materials=mat_single, air_absorption=True
    )
    room_multi = pra.ShoeBox(
        [10.0, 10.0, 5.0], fs=fs, materials=mat_multi, air_absorption=True
    )

    # Single-band wall material + air_absorption=True must evaluate all octave bands
    for formula in ("sabine", "eyring"):
        np.testing.assert_allclose(
            room_single.rt60_theory(formula=formula, per_band=True),
            room_multi.rt60_theory(formula=formula, per_band=True),
            rtol=1e-12,
        )
        assert np.isclose(
            room_single.rt60_theory(formula=formula),
            room_multi.rt60_theory(formula=formula),
            rtol=1e-12,
        )

    # Check exact per-band values against pra.rt60_eyring / pra.rt60_sabine
    S_sb = sum(w.area() for w in room_multi.walls)
    for formula, fn in [("sabine", pra.rt60_sabine), ("eyring", pra.rt60_eyring)]:
        expected = np.array(
            [
                fn(S_sb, room_multi.volume, 0.1, m, room_multi.c)
                for m in room_multi.air_absorption
            ]
        )
        np.testing.assert_allclose(
            room_multi.rt60_theory(formula=formula, per_band=True),
            expected,
            rtol=1e-6,
        )

    # Compare 6-wall ShoeBox against a 12-wall room with identical V, S, and alpha:
    # subdivide two opposite walls of the 10x10 floor into 2 segments each (extra vertices)
    corners_sub = np.array([[0, 5, 10, 10, 5, 0], [0, 0, 0, 10, 10, 10]], dtype=float)
    room_sub = pra.Room.from_corners(
        corners_sub, fs=fs, materials=mat_multi, air_absorption=True
    )
    room_sub.extrude(5.0, materials=mat_multi)
    assert len(room_sub.walls) > len(room_multi.walls)

    for formula in ("sabine", "eyring"):
        np.testing.assert_allclose(
            room_sub.rt60_theory(formula=formula, per_band=True),
            room_multi.rt60_theory(formula=formula, per_band=True),
            rtol=1e-6,
        )
        assert np.isclose(
            room_sub.rt60_theory(formula=formula),
            room_multi.rt60_theory(formula=formula),
            rtol=1e-6,
        )


def test_rt60_theory_broadband_edc_matches_simulation():
    """Broadband EDC aggregation should be exact for uniform bands and track simulated RT60."""
    # Uniform multiband (no air absorption) must equal the common band RT60 identically
    mat_unif = pra.Material(
        energy_absorption={"coeffs": [0.2] * 7, "center_freqs": 125 * 2 ** np.arange(7)}
    )
    r_unif = pra.ShoeBox(room_dim, fs=fs, materials=mat_unif, air_absorption=False)
    for formula in ("sabine", "eyring"):
        bands = r_unif.rt60_theory(formula=formula, per_band=True)
        assert np.isclose(r_unif.rt60_theory(formula=formula), bands[0], rtol=1e-12)

    # Strongly frequency-dependent absorption: broadband RT60 should be governed by
    # slower low-frequency bands rather than collapsing to the fast high-frequency band
    mat_soft = pra.Material(
        energy_absorption={
            "coeffs": [0.05, 0.08, 0.15, 0.25, 0.40, 0.55, 0.65],
            "center_freqs": 125 * 2 ** np.arange(7),
        },
        scattering=0.5,
    )
    pra.random.seed(0)
    r_soft = pra.ShoeBox(
        [8.0, 6.0, 3.5],
        fs=fs,
        materials=mat_soft,
        max_order=0,
        ray_tracing=True,
        air_absorption=True,
    )
    r_soft.set_ray_tracing(
        n_rays=20000, receiver_radius=0.5, energy_thres=1e-10, time_thres=6.0
    )
    r_soft.add_source([2.0, 2.0, 1.5]).add_microphone([6.0, 4.0, 1.5])
    r_soft.compute_rir()

    rt60_meas = r_soft.measure_rt60(decay_db=60)[0, 0]
    rt60_thy = r_soft.rt60_theory(formula="eyring")
    assert abs(rt60_thy - rt60_meas) / rt60_meas < 0.05


def test_rt60_measure():
    # Create the room
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material("curtains_cotton_0.5"),
        max_order=10,
    )

    # place the source in the room
    room.add_source([2.5, 3.73, 1.76])

    # place a microphone in the room
    room.add_microphone([6.3, 4.87, 1.2])

    room.compute_rir()

    room.measure_rt60()


if __name__ == "__main__":
    test_rt60_theory_single_band()
    test_rt60_theory_multi_band()
    test_rt60_measure()
