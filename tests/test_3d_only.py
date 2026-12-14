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


@pytest.mark.parametrize("dims", [[4.0, 3.0], [4.0, 3.0, 2.0, 1.0], [[4.0, 3.0, 2.0]]])
def test_invalid_shoebox_dims_rejected(dims):
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.ShoeBox(dims, fs=8000, max_order=1)


@pytest.mark.parametrize("dim", [1, 2, 4])
def test_invalid_anechoic_dim_rejected(dim):
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.AnechoicRoom(dim=dim, fs=8000)


def test_2d_wall_factory_and_empty_room_rejected():
    corners_2d = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.wall_factory(corners_2d, [0.2], [0.1])

    with pytest.raises(ValueError, match="at least 4 3D walls"):
        pra.Room([])


def test_subclasses_reject_from_corners():
    with pytest.raises(TypeError, match="ShoeBox.from_corners"):
        pra.ShoeBox.from_corners(_square_corners())

    with pytest.raises(TypeError, match="AnechoicRoom.from_corners"):
        pra.AnechoicRoom.from_corners(_square_corners())


def test_from_corners_rejects_sources_mics_and_degenerate_polygons():
    src = pra.SoundSource([1.0, 1.0, 1.0])
    mics = pra.MicrophoneArray(np.array([[2.0], [2.0], [1.0]]), fs=8000)

    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.Room.from_corners(_square_corners(), sources=[src])

    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        pra.Room.from_corners(_square_corners(), mics=mics)

    collinear = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="degenerate zero-area"):
        pra.Room.from_corners(collinear)

    non_finite = np.array([[0.0, np.nan, 1.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        pra.Room.from_corners(non_finite)


@pytest.mark.parametrize(
    "call",
    [
        lambda r: r.add(pra.SoundSource([1.0, 1.0, 1.0])),
        lambda r: r.add_soundsource(pra.SoundSource([1.0, 1.0, 1.0])),
        lambda r: r.add_source([1.0, 1.0]),
        lambda r: r.add_microphone([2.0, 2.0]),
        lambda r: r.add_microphone_array(np.array([[2.0], [2.0]])),
        lambda r: r.image_source_model(),
        lambda r: r.ray_tracing(),
        lambda r: r.compute_rir(),
        lambda r: r.simulate(),
        lambda r: r.rt60_theory(),
        lambda r: r.measure_rt60(),
        lambda r: r.is_inside([1.0, 1.0]),
        lambda r: r.get_volume(),
        lambda r: r.volume,
        lambda r: r.get_bbox(),
        lambda r: r.get_wall_by_name("0"),
        lambda r: r.to_geometry(),
        lambda r: r.to_simulator(),
        lambda r: r.plot(),
        lambda r: r.plot_rir(),
    ],
)
def test_unextruded_from_corners_rejects_simulation_and_queries(call):
    room = pra.Room.from_corners(_square_corners(), fs=8000, max_order=1)
    with pytest.raises(ValueError, match="2D room simulation has been removed"):
        call(room)


def test_extrude_validation_preserves_footprint_on_error():
    room = pra.Room.from_corners(_square_corners(), fs=8000, max_order=1)

    for bad_h in [0.0, -2.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="Extrusion height"):
            room.extrude(bad_h)
        assert room.dim == 2

    for bad_v in [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0], [0.0, np.nan, 1.0]]:
        with pytest.raises(ValueError, match="v_vec"):
            room.extrude(2.5, v_vec=bad_v)
        assert room.dim == 2

    # Room can still be extruded cleanly after failed attempts
    room.extrude(2.5)
    assert room.dim == 3
    assert np.isclose(room.get_volume(), 30.0)

    # Calling extrude twice or on ShoeBox fails cleanly
    with pytest.raises(ValueError, match="Can only extrude"):
        room.extrude(2.5)

    sb = pra.ShoeBox([4.0, 3.0, 2.5], fs=8000)
    with pytest.raises(ValueError, match="Can only extrude"):
        sb.extrude(2.5)


def test_from_corners_extrude_multiband_materials_not_mutated_and_cw_remapped():
    flat_mat = pra.Material(0.2)
    mb_mat = pra.Material("hard_surface")

    # Pre-extrusion is_multi_band reflects footprint materials
    r_mb = pra.Room.from_corners(_square_corners(), fs=16000, materials=mb_mat)
    assert r_mb.is_multi_band is True

    # Flat side wall + multi-band floor/ceiling must NOT mutate caller's flat_mat
    r_mix = pra.Room.from_corners(_square_corners(), fs=16000, materials=flat_mat)
    assert r_mix.is_multi_band is False
    r_mix.extrude(3.0, materials=mb_mat)
    assert r_mix.is_multi_band is True
    assert len(flat_mat.absorption_coeffs) == 1
    assert np.isclose(flat_mat.absorption_coeffs[0], 0.2)

    # Clockwise corners with distinct per-wall materials preserve edge-to-material mapping
    ccw = _square_corners()  # edges: south(0.1), east(0.2), north(0.3), west(0.4)
    cw = ccw[:, ::-1]
    # In CW order: (0,3)->(4,3)=north, (4,3)->(4,0)=east, (4,0)->(0,0)=south, (0,0)->(0,3)=west
    cw_mats = [
        pra.Material(0.3),  # north
        pra.Material(0.2),  # east
        pra.Material(0.1),  # south
        pra.Material(0.4),  # west
    ]
    r_cw = pra.Room.from_corners(cw, fs=16000, materials=cw_mats).extrude(3.0)
    # Match each side wall by its centroid (x, y)
    abs_by_center = {}
    for w in r_cw.walls:
        if w.name in ("floor", "ceiling"):
            continue
        cx, cy = np.mean(w.corners[:2, :], axis=1)
        abs_by_center[(round(float(cx), 1), round(float(cy), 1))] = float(
            w.absorption[0]
        )
    assert np.isclose(abs_by_center[(2.0, 0.0)], 0.1)  # south
    assert np.isclose(abs_by_center[(4.0, 1.5)], 0.2)  # east
    assert np.isclose(abs_by_center[(2.0, 3.0)], 0.3)  # north
    assert np.isclose(abs_by_center[(0.0, 1.5)], 0.4)  # west


def test_set_ray_tracing_and_air_absorption_before_extrude():
    # Use a hist_bin_size where fs * (1001 / fs) rounds below 1001 if re-floored naively
    fs = 8000
    bin_size = 1001 / fs + 1e-12
    room = pra.Room.from_corners(
        _square_corners(),
        fs=fs,
        max_order=1,
        materials=pra.Material(0.3),
        air_absorption=True,
    )
    room.set_ray_tracing(n_rays=None, receiver_radius=0.4, hist_bin_size=bin_size)
    samples_before = room.rt_args["hist_bin_size_samples"]
    assert samples_before == 1001

    room.extrude(2.5, materials=pra.Material(0.3))
    assert room.rt_args["hist_bin_size_samples"] == samples_before
    assert room.rt_args["n_rays"] > 0

    room.set_ray_tracing(n_rays=200)
    room.add_source([1.0, 1.0, 1.0], signal=np.ones(16))
    room.add_microphone([2.5, 2.0, 1.2])
    room.compute_rir()
    assert np.all(np.isfinite(room.rir[0][0]))


def test_is_inside_validates_shape_for_all_room_types():
    sb = pra.ShoeBox([4.0, 3.0, 2.5], fs=8000)
    gen = pra.Room.from_corners(_square_corners(), fs=8000).extrude(2.5)
    an = pra.AnechoicRoom(dim=3, fs=8000)

    for room in (sb, gen, an):
        assert room.is_inside([1.0, 1.0, 1.0]) is True
        for bad_pos in [
            1.0,
            [1.0],
            [1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [[1.0], [1.0], [1.0]],
        ]:
            with pytest.raises(ValueError, match="Dimension of room"):
                room.is_inside(bad_pos)

    assert sb.is_inside([5.0, 1.0, 1.0]) is False
    assert gen.is_inside([5.0, 1.0, 1.0]) is False


def test_extrude_normalizes_v_vec_and_from_corners_accepts_material_tuple():
    mats_tuple = tuple(pra.Material(0.1 * (i + 1)) for i in range(4))
    room = pra.Room.from_corners(_square_corners(), fs=8000, materials=mats_tuple)
    # Non-unit v_vec is normalized to match RoomGeometry.from_footprint
    room.extrude(3.0, v_vec=[0.0, 0.0, 2.0])
    assert np.isclose(room.get_volume(), 36.0)
    geo = pra.RoomGeometry.from_footprint(
        _square_corners().T, height=3.0, v_vec=[0.0, 0.0, 2.0]
    )
    assert np.isclose(room.get_volume(), geo.volume)

    with pytest.raises(TypeError, match="Expected Material"):
        pra.Room.from_corners(_square_corners(), materials=[0.2, 0.2, 0.2, 0.2])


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
