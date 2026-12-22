"""Tests for 2D room simulation deprecation warnings."""

import warnings

import numpy as np
import pytest

import pyroomacoustics as pra


def _square_corners():
    return np.array([[0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 3.0, 3.0]])


def test_2d_shoebox_warns_once():
    with pytest.warns(DeprecationWarning, match="2D room simulation is deprecated"):
        room = pra.ShoeBox([4.0, 3.0], fs=8000, max_order=1)

    room.add_source([1.0, 1.0], signal=np.ones(16))
    room.add_microphone([2.5, 2.0])

    # Subsequent simulation calls on the same room should not repeat the warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        room.compute_rir()
        room.simulate()
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_2d_anechoic_warns_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        room = pra.AnechoicRoom(dim=2, fs=8000)

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 1
    assert "2D room simulation is deprecated" in str(dep_warnings[0].message)
    assert room.dim == 2


@pytest.mark.parametrize(
    "action",
    ["image_source_model", "ray_tracing", "compute_rir", "simulate", "rt60_theory"],
)
def test_2d_from_corners_warns_on_simulation(action):
    # Construction alone does not warn so Room.from_corners(...).extrude(...) stays quiet
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        room = pra.Room.from_corners(
            _square_corners(),
            fs=8000,
            max_order=1,
            materials=pra.Material(0.3),
            ray_tracing=(action == "ray_tracing"),
        )
        if action == "ray_tracing":
            room.set_ray_tracing(n_rays=200)
        room.add_source([1.0, 1.0], signal=np.ones(16))
        room.add_microphone([2.5, 2.0])

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    with pytest.warns(DeprecationWarning, match="2D room simulation is deprecated"):
        getattr(room, action)()


def test_3d_extruded_from_corners_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        room = pra.Room.from_corners(
            _square_corners(), fs=8000, max_order=1, materials=pra.Material(0.3)
        )
        room.extrude(2.5, materials=pra.Material(0.3))
        room.add_source([1.0, 1.0, 1.0], signal=np.ones(16))
        room.add_microphone([2.5, 2.0, 1.2])
        room.compute_rir()
        room.simulate()
        room.rt60_theory()

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_3d_rooms_do_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        sb = pra.ShoeBox([4.0, 3.0, 2.5], fs=8000, max_order=1)
        sb.add_source([1.0, 1.0, 1.0], signal=np.ones(16))
        sb.add_microphone([2.5, 2.0, 1.2])
        sb.compute_rir()
        sb.simulate()

        an = pra.AnechoicRoom(dim=3, fs=8000)
        an.add_source([1.0, 1.0, 1.0], signal=np.ones(16))
        an.add_microphone([2.5, 2.0, 1.2])
        an.simulate()

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
