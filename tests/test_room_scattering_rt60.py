import numpy as np
import pytest

import pyroomacoustics as pra

RT60_EPS = 0.15


def get_rt60(scattering_coeff):
    # Create the 2D L-shaped room from the floor polygon
    pol = np.array([[0, 0], [0, 10], [7.5, 10], [7.5, 6], [5, 6], [5, 0]]).T
    mat = pra.Material(0.15, scattering_coeff)
    room = pra.Room.from_corners(
        pol,
        fs=16000,
        materials=mat,
        max_order=3,
        ray_tracing=True,
        air_absorption=False,
    )

    # Create the 3D room by extruding the 2D by 10 meters
    height = 10.0
    room.extrude(height, materials=mat)

    room.set_ray_tracing(receiver_radius=0.5)

    # Add a source somewhere in the room
    source_box = np.array([2.5, 4.0, 10.0])
    source_pos = np.random.rand(3, 3) * source_box[:, None]
    source_pos += np.array([[5.0, 6.0, 0.0]]).T
    for p in source_pos.T:
        room.add_source(p)

    # Add a microphone
    mic_box = np.array([5.0, 10.0, 10.0])
    mic_pos = np.random.rand(3, 3) * mic_box[:, None]
    room.add_microphone_array(mic_pos)

    room.compute_rir()
    rt60_emp = np.median(room.measure_rt60(decay_db=30.0))
    rt60_thy = room.rt60_theory(formula="sabine")
    return rt60_emp, rt60_thy


def test_scattering_rt60():
    np.random.seed(0)
    pra.random.seed(0)

    rt60, rt60_sabine = get_rt60(scattering_coeff=0.5)

    assert abs(rt60 - rt60_sabine) < RT60_EPS


@pytest.mark.parametrize("scattering_coeff", [0.2, 0.5, 0.7, 1.0])
def test_scattering_rt60_unbiased_across_scattering(scattering_coeff):
    """Verify Russian-roulette scattering tracks Eyring RT60 without s-dependent bias."""
    pra.random.seed(0)
    room = pra.ShoeBox(
        [8.0, 6.0, 3.2],
        fs=16000,
        materials=pra.Material(0.05, scattering_coeff),
        max_order=0,
        ray_tracing=True,
        air_absorption=False,
    )
    rt60_eyring = room.rt60_theory(formula="eyring")
    room.set_ray_tracing(
        n_rays=20000,
        receiver_radius=0.5,
        energy_thres=1e-10,
        time_thres=2.5 * rt60_eyring,
        hist_bin_size=0.004,
    )
    room.add_source([2.0, 2.0, 1.5])
    room.add_microphone([6.0, 4.5, 1.5])
    room.compute_rir()

    rt60_meas = room.measure_rt60(decay_db=30.0)[0, 0]
    rel_err = abs(rt60_meas - rt60_eyring) / rt60_eyring
    assert rel_err < 0.04, (
        f"s={scattering_coeff}: measured RT60={rt60_meas:.3f}s vs "
        f"Eyring={rt60_eyring:.3f}s (rel_err={rel_err:.3%})"
    )


def test_scattering_nonuniform_flat_room_monotonic():
    """Verify RT60 decreases monotonically with scattering in a flat room
    with an absorptive ceiling (catches vector-mixing normal-collimation dip).
    """
    t30_by_s = {}
    for s in (0.2, 0.5, 1.0):
        pra.random.seed(0)
        mats = {
            "ceiling": pra.Material(0.70, s),
            "floor": pra.Material(0.05, s),
            "east": pra.Material(0.05, s),
            "west": pra.Material(0.05, s),
            "north": pra.Material(0.05, s),
            "south": pra.Material(0.05, s),
        }
        room = pra.ShoeBox(
            [10.0, 8.0, 3.0],
            fs=16000,
            materials=mats,
            max_order=0,
            ray_tracing=True,
            air_absorption=False,
        )
        room.set_ray_tracing(
            n_rays=20000,
            receiver_radius=0.5,
            energy_thres=1e-10,
            time_thres=4.0,
            hist_bin_size=0.004,
        )
        room.add_source([2.5, 2.5, 1.5])
        room.add_microphone([7.5, 5.5, 1.5])
        room.compute_rir()
        t30_by_s[s] = room.measure_rt60(decay_db=30.0)[0, 0]

    assert (
        t30_by_s[0.2] > t30_by_s[0.5] > t30_by_s[1.0] * 1.05
    ), f"Expected monotonic decay toward diffuse limit: {t30_by_s}"


if __name__ == "__main__":
    # test_scattering_rt60()
    import matplotlib.pyplot as plt

    scat_coeff = np.linspace(0.0, 1.0, 11)

    rt60_measured = []
    for sc in scat_coeff:
        rt60, rt60_thy = get_rt60(scattering_coeff=sc)
        rt60_measured.append(rt60)

    fig, ax = plt.subplots()
    ax.plot(scat_coeff, rt60_measured, label="measured")
    ax.plot(scat_coeff, np.ones(11) * rt60_thy, label="Sabine")
    plt.show()
