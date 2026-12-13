"""Tests verifying 2D room simulation removal and 3D-only enforcement."""

import warnings

import numpy as np
import pytest

import pyroomacoustics as pra


def _square_corners():
    return np.array([[0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 3.0, 3.0]])


def test_libroom_2d_room_bindings_removed_and_2d_geometry_kept():
    assert not hasattr(pra.libroom, "Room2D")
    assert not hasattr(pra.libroom, "Wall2D")
    assert not hasattr(pra.libroom, "Microphone2D")

    # 2D computational geometry helpers remain available for 3D walls / footprints
    assert hasattr(pra.libroom, "area_2d_polygon")
    assert hasattr(pra.libroom, "is_inside_2d_polygon")
    assert hasattr(pra.libroom, "ccw3p")
    assert hasattr(pra.libroom, "intersection_2d_segments")
    assert hasattr(pra.libroom, "check_intersection_2d_segments")
    assert np.isclose(pra.libroom.area_2d_polygon(_square_corners()), 12.0)


def test_2d_shoebox_rejected():
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.ShoeBox([4.0, 3.0], fs=8000, max_order=1)


def test_2d_anechoic_rejected():
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.AnechoicRoom(dim=2, fs=8000)


def test_2d_wall_factory_rejected():
    corners_2d = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.wall_factory(corners_2d, [0.2], [0.1])


def test_from_corners_rejects_sources_and_mics_before_extrude():
    src = pra.SoundSource([1.0, 1.0, 1.0])
    mics = pra.MicrophoneArray(np.array([[2.0], [2.0], [1.0]]), fs=8000)

    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.Room.from_corners(_square_corners(), sources=[src])

    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.Room.from_corners(_square_corners(), mics=mics)


@pytest.mark.parametrize(
    "call",
    [
        lambda r: r.add_source([1.0, 1.0]),
        lambda r: r.add_microphone([2.0, 2.0]),
        lambda r: r.add_microphone_array(np.array([[2.0], [2.0]])),
        lambda r: r.image_source_model(),
        lambda r: r.ray_tracing(),
        lambda r: r.compute_rir(),
        lambda r: r.simulate(),
        lambda r: r.rt60_theory(),
        lambda r: r.is_inside([1.0, 1.0]),
        lambda r: r.get_volume(),
        lambda r: r.get_bbox(),
        lambda r: r.to_geometry(),
        lambda r: r.plot(),
    ],
)
def test_unextruded_from_corners_rejects_simulation_and_queries(call):
    room = pra.Room.from_corners(_square_corners(), fs=8000, max_order=1)
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        call(room)


def test_from_corners_extrude_in_place_and_chained():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        room = pra.Room.from_corners(
            _square_corners(),
            fs=8000,
            max_order=1,
            materials=pra.Material(0.3),
            ray_tracing=True,
        ).extrude(2.5, materials=pra.Material(0.3))

        assert room.dim == 3
        assert np.isclose(room.get_volume(), 30.0)
        assert room.rt_args["n_rays"] > 0
        assert room.get_wall_by_name("floor") is not None
        assert room.get_wall_by_name("ceiling") is not None

        room.set_ray_tracing(n_rays=200)
        room.add_source([1.0, 1.0, 1.0], signal=np.ones(16))
        room.add_microphone([2.5, 2.0, 1.2])
        room.compute_rir()
        room.simulate()
        assert room.rt60_theory() > 0.0

    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_3d_rooms_work_without_warnings():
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
