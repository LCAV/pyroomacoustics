# Tests for on-demand ISM reflection wall-sequence & 3D path reconstruction (#455).
import copy
import pickle

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.simulation import (
    AnechoicGeometry,
    ISMConfig,
    ISMPaths,
    Microphone,
    RayTracingConfig,
    ReflectionPath,
    RoomGeometry,
    ShoeBoxGeometry,
    Simulator,
    Source,
)


def _wall_plane(corners: np.ndarray):
    rel = corners - corners[0]
    cross_sum = np.sum(np.cross(rel[:-1], rel[1:]), axis=0)
    normal = cross_sum / np.linalg.norm(cross_sum)
    return corners[0], normal


def _assert_physical_path(
    path: ReflectionPath,
    geometry: RoomGeometry,
    ism_paths: ISMPaths,
    *,
    check_image_dist: bool = True,
    check_attenuation: bool = True,
):
    """Verify geometric and acoustic invariants of a reconstructed ReflectionPath."""
    k = path.order
    assert path.wall_indices.shape == (k,)
    assert len(path.wall_names) == k
    assert path.bounce_points.shape == (k, 3)
    assert path.points.shape == (k + 2, 3)
    assert np.allclose(path.points[0], path.source_position)
    assert np.allclose(path.points[-1], path.mic_position)
    if k > 0:
        assert np.allclose(path.points[1:-1], path.bounce_points)

    # Read-only immutability
    with pytest.raises(ValueError):
        path.points[0, 0] = 999.0
    if k > 0:
        with pytest.raises(ValueError):
            path.wall_indices[0] = 999

    # Wall names match indices
    expected_names = tuple(geometry.wall_names[int(w)] for w in path.wall_indices)
    assert path.wall_names == expected_names

    # Total path length matches polyline sum and (if unperturbed) ||image - mic||
    seg_vecs = np.diff(path.points, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    assert np.isclose(path.path_length, float(np.sum(seg_lens)), atol=1e-10)
    if check_image_dist:
        img_dist = float(
            np.linalg.norm(ism_paths.images[path.image_index] - path.mic_position)
        )
        assert np.isclose(path.path_length, img_dist, atol=1e-4)

    # Departure direction matches C++ ISM source_directions (when first segment non-zero)
    if seg_lens[0] > 1e-4:
        dep_dir = seg_vecs[0] / seg_lens[0]
        expected_dir = ism_paths.source_directions[path.mic_index, path.image_index]
        assert np.allclose(dep_dir, expected_dir, atol=1e-4)

    # Every bounce lies on its wall plane and obeys the law of specular reflection
    for r in range(k):
        w_idx = int(path.wall_indices[r])
        o_w, n_w = _wall_plane(geometry.wall_corners[w_idx])
        bp = path.bounce_points[r]
        plane_dist = abs(float(np.dot(bp - o_w, n_w)))
        assert plane_dist < 1e-4, f"Bounce {r} off wall {w_idx} plane by {plane_dist}"

        # Law of specular reflection when incident and outgoing segments are non-degenerate
        if seg_lens[r] > 1e-5 and seg_lens[r + 1] > 1e-5:
            d_in = seg_vecs[r] / seg_lens[r]
            d_out = seg_vecs[r + 1] / seg_lens[r + 1]
            expected_out = d_in - 2.0 * float(np.dot(d_in, n_w)) * n_w
            assert np.allclose(d_out, expected_out, atol=1e-4)

    # Cumulative attenuation matches product of wall transmissions
    if check_attenuation and not geometry.is_anechoic:
        att = 1.0
        for w_idx in path.wall_indices.tolist():
            alpha = float(geometry.materials[w_idx].absorption_coeffs[0])
            att *= np.sqrt(1.0 - alpha)
        assert np.isclose(
            att, float(ism_paths.attenuations[0, path.image_index]), atol=1e-5
        )


def _cube_mesh(dims=(5.0, 4.0, 3.0)):
    lx, ly, lz = dims
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [lx, 0.0, 0.0],
            [lx, ly, 0.0],
            [0.0, ly, 0.0],
            [0.0, 0.0, lz],
            [lx, 0.0, lz],
            [lx, ly, lz],
            [0.0, ly, lz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def test_shoebox_path_reconstruction_all_invariants():
    # Distinct absorption per wall so attenuation product uniquely verifies wall counts.
    mats = {
        "west": pra.Material(0.11),
        "east": pra.Material(0.17),
        "south": pra.Material(0.23),
        "north": pra.Material(0.29),
        "floor": pra.Material(0.37),
        "ceiling": pra.Material(0.43),
    }
    geo = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=mats)
    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=4))

    src = [Source([1.3, 1.1, 1.4])]
    mics = [Microphone([3.7, 2.8, 1.9]), Microphone([0.8, 3.1, 0.6])]
    res = sim.compute_rir(src, mics, return_paths=True)
    paths = res.ism_paths[0]

    assert paths.n_mics == 2
    assert paths.n_images == 129  # 1 + 6 + 18 + 38 + 66 = 129 for 3D order 4

    for m in range(2):
        all_paths = paths.reconstruct_paths(m)
        assert len(all_paths) == paths.n_images
        for p in all_paths:
            _assert_physical_path(p, geo, paths)
            # Every bounce point stays inside [0, Lx] x [0, Ly] x [0, Lz]
            if p.order > 0:
                assert np.all(p.bounce_points >= -1e-9)
                assert np.all(p.bounce_points <= geo.dims[None, :] + 1e-9)

        # Filtered by max_order
        early = paths.reconstruct_paths(m, max_order=1)
        assert len(early) == 7  # 1 direct + 6 first-order
        assert all(p.order <= 1 for p in early)


def test_shoebox_mic_dependent_wall_order_and_single_axis():
    geo = ShoeBoxGeometry([4.0, 4.0, 3.0], materials=pra.Material(0.2))
    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=2))

    # Source at (1.0, 1.0, 1.5); image (-1, -1, 0) is at (-1.0, -1.0, 1.5).
    # Mic 0 at (0.3, 3.0, 1.5): segment (-1,-1) -> (0.3,3.0) crosses y=0 BEFORE x=0
    #   going mic->image? Let's trace source->mic:
    #   from (-1,-1) to (0.3, 3.0): x=0 at s=(0-(-1))/1.3 = 0.769; y=0 at s=1/4 = 0.25
    #   so from source->mic: hits south (y=0) FIRST, then west (x=0) SECOND!
    # Mic 1 at (3.0, 0.3, 1.5): symmetric -> hits west (x=0) FIRST, then south (y=0) SECOND!
    src = [Source([1.0, 1.0, 1.5])]
    mics = [Microphone([0.3, 3.0, 1.5]), Microphone([3.0, 0.3, 1.5])]
    paths = sim.compute_rir(src, mics, return_paths=True).ism_paths[0]

    # Locate image (-1, -1, 0)
    matches = np.flatnonzero(
        (paths.orders_xyz[:, 0] == -1)
        & (paths.orders_xyz[:, 1] == -1)
        & (paths.orders_xyz[:, 2] == 0)
    )
    assert matches.size == 1
    img_idx = int(matches[0])

    # Multi-axis image without mic must raise ValueError
    with pytest.raises(ValueError, match="multi-axis"):
        paths.wall_sequence(img_idx)

    p0 = paths.reconstruct_path(0, img_idx)
    p1 = paths.reconstruct_path(1, img_idx)
    assert p0.wall_names == ("south", "west")
    assert p1.wall_names == ("west", "south")
    assert paths.wall_sequence(img_idx, mic=0) == (2, 0)
    assert paths.wall_sequence(img_idx, mic=1) == (0, 2)
    _assert_physical_path(p0, geo, paths)
    _assert_physical_path(p1, geo, paths)

    # Single-axis order-2 image (2, 0, 0): source -> west (0) -> east (1) -> mic,
    # independent of mic position!
    idx_200 = int(
        np.flatnonzero(
            (paths.orders_xyz[:, 0] == 2)
            & (paths.orders_xyz[:, 1] == 0)
            & (paths.orders_xyz[:, 2] == 0)
        )[0]
    )
    assert paths.wall_sequence(idx_200) == (0, 1)
    assert paths.wall_sequence(idx_200, mic=0) == (0, 1)
    assert paths.wall_sequence(idx_200, mic=1) == (0, 1)

    # Order-0 direct path returns empty tuple without mic
    idx_000 = int(np.flatnonzero(paths.orders == 0)[0])
    assert paths.wall_sequence(idx_000) == ()


def test_shoebox_corner_hit_boundary_and_rand_ism():
    geo = ShoeBoxGeometry([4.0, 4.0, 3.0], materials=pra.Material(0.2))

    # 1. Exact edge hit: source (1, 1, 1.5), mic (2, 2, 1.5), image (-1, -1, 0) at (-1, -1, 1.5)
    # Ray passes right through (0, 0, 1.5) hitting west and south simultaneously.
    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=2))
    paths = sim.compute_rir(
        [Source([1.0, 1.0, 1.5])], [Microphone([2.0, 2.0, 1.5])], return_paths=True
    ).ism_paths[0]
    idx = int(
        np.flatnonzero(
            (paths.orders_xyz[:, 0] == -1)
            & (paths.orders_xyz[:, 1] == -1)
            & (paths.orders_xyz[:, 2] == 0)
        )[0]
    )
    p = paths.reconstruct_path(0, idx)
    assert p.order == 2
    assert set(p.wall_names) == {"west", "south"}
    assert np.allclose(p.bounce_points[0], [0.0, 0.0, 1.5])
    assert np.allclose(p.bounce_points[1], [0.0, 0.0, 1.5])
    assert np.isclose(p.path_length, np.linalg.norm(paths.images[idx] - p.mic_position))

    # 2. Degenerate boundary case: source & mic both sitting on x=0 wall
    paths_b = sim.compute_rir(
        [Source([0.0, 1.0, 1.5])], [Microphone([0.0, 2.5, 1.5])], return_paths=True
    ).ism_paths[0]
    for p_b in paths_b.reconstruct_paths(0):
        assert np.all(np.isfinite(p_b.points))
        assert np.isclose(
            p_b.path_length,
            np.linalg.norm(paths_b.images[p_b.image_index] - p_b.mic_position),
            atol=1e-4,
        )

    # 3. Randomized ISM: images are jittered, but reconstruct_path still yields exact bounces
    sim_rand = Simulator(
        geo, fs=16000, ism=ISMConfig(max_order=2, use_rand_ism=True, max_rand_disp=0.05)
    )
    paths_rand = sim_rand.compute_rir(
        [Source([1.3, 1.1, 1.4])],
        [Microphone([3.2, 2.7, 1.8])],
        seed=42,
        return_paths=True,
    ).ism_paths[0]
    for p_r in paths_rand.reconstruct_paths(0):
        _assert_physical_path(p_r, geo, paths_rand, check_image_dist=False)


def test_general_convex_room_matches_shoebox_paths():
    dims = [5.0, 4.0, 3.0]
    mat = pra.Material(0.25)
    geo_sb = ShoeBoxGeometry(dims, materials=mat)
    geo_fp = RoomGeometry.from_footprint(
        [[0, 0], [5, 0], [5, 4], [0, 4]], height=3.0, materials=mat
    )
    verts, faces = _cube_mesh(dims)
    geo_mesh = RoomGeometry.from_mesh(verts, faces, materials=mat)

    src = [Source([1.2, 1.3, 1.1])]
    mic = [Microphone([3.6, 2.9, 2.1])]

    paths_sb = (
        Simulator(geo_sb, fs=16000, ism=ISMConfig(max_order=3))
        .compute_rir(src, mic, return_paths=True)
        .ism_paths[0]
    )
    paths_fp = (
        Simulator(geo_fp, fs=16000, ism=ISMConfig(max_order=3))
        .compute_rir(src, mic, return_paths=True)
        .ism_paths[0]
    )
    paths_mesh = (
        Simulator(geo_mesh, fs=16000, ism=ISMConfig(max_order=3))
        .compute_rir(src, mic, return_paths=True)
        .ism_paths[0]
    )

    rec_sb = paths_sb.reconstruct_paths(0)
    rec_fp = paths_fp.reconstruct_paths(0)
    rec_mesh = paths_mesh.reconstruct_paths(0)

    assert len(rec_fp) == len(rec_sb)
    assert len(rec_mesh) == len(rec_sb)

    for p in rec_fp:
        _assert_physical_path(p, geo_fp, paths_fp)
    for p in rec_mesh:
        _assert_physical_path(p, geo_mesh, paths_mesh)

    # Sorted path lengths & bounce geometries match to float64 precision between
    # ShoeBox, extruded polygon box, and triangulated mesh box!
    def _sort_paths(plist):
        return sorted(
            plist,
            key=lambda p: (
                p.order,
                round(p.path_length, 6),
                tuple(np.round(p.bounce_points.ravel(), 5)),
            ),
        )

    for other in (rec_fp, rec_mesh):
        for p_ref, p_oth in zip(_sort_paths(rec_sb), _sort_paths(other)):
            assert p_oth.order == p_ref.order
            assert np.isclose(p_oth.path_length, p_ref.path_length, atol=1e-10)
            assert np.allclose(p_oth.bounce_points, p_ref.bounce_points, atol=1e-10)


def test_non_convex_l_room_invisible_parent_reconstruction():
    # L-shaped room: source in top-left wing, mic in bottom-right wing around the corner.
    # Direct path is occluded, and some order-2 / order-3 visible reflections have
    # order-1 parents that are NOT visible to the mic!
    l_corners = [[0, 0], [6, 0], [6, 2], [2, 2], [2, 5], [0, 5]]
    mats = [pra.Material(0.1 + 0.05 * i) for i in range(6)]
    geo = RoomGeometry.from_footprint(
        l_corners,
        height=3.0,
        materials=mats,
        floor_material=pra.Material(0.45),
        ceiling_material=pra.Material(0.5),
    )
    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=3))
    src = [Source([1.0, 4.2, 1.5])]
    mic = [Microphone([5.2, 0.8, 1.5])]

    paths = sim.compute_rir(src, mic, return_paths=True).ism_paths[0]
    rec = paths.reconstruct_paths(0)
    assert len(rec) > 0

    # Verify direct path is occluded (order 0 not visible)
    assert all(p.order >= 1 for p in rec)

    # Verify we actually reconstructed higher-order paths whose intermediate prefix
    # wall sequence is NOT present as a visible lower-order image!
    visible_seqs = {paths.wall_sequence(p.image_index) for p in rec}
    has_missing_parent = any(
        p.order >= 2 and paths.wall_sequence(p.image_index)[:-1] not in visible_seqs
        for p in rec
    )
    assert (
        has_missing_parent
    ), "Expected at least one visible path with an occluded parent"

    for p in rec:
        _assert_physical_path(p, geo, paths)
        assert paths.wall_sequence(p.image_index) == tuple(p.wall_indices.tolist())
        assert paths.wall_sequence(p.image_index, mic=0) == tuple(
            p.wall_indices.tolist()
        )
        # Midpoint of every path segment must lie strictly inside the non-convex L-room!
        for k in range(p.points.shape[0] - 1):
            mid = 0.5 * (p.points[k] + p.points[k + 1])
            assert geo.is_inside(mid, include_borders=True)


def test_anechoic_direct_path_and_equality():
    geo = AnechoicGeometry()
    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=0))
    paths = sim.compute_rir(
        [Source([1.0, 2.0, 3.0])], [Microphone([4.0, 6.0, 3.0])], return_paths=True
    ).ism_paths[0]

    assert paths.wall_sequence(0) == ()
    assert paths.wall_sequence(0, mic=0) == ()
    p = paths.reconstruct_path(0, 0)
    assert p.order == 0
    assert p.wall_indices.shape == (0,)
    assert p.wall_names == ()
    assert p.bounce_points.shape == (0, 3)
    assert np.isclose(p.path_length, 5.0)
    assert p == paths.reconstruct_path(0, 0)


def test_legacy_soundsource_wall_sequence_issue_455():
    # 1. General non-convex L-shaped room via legacy Room API
    l_corners = np.array(
        [[0, 0], [6, 0], [6, 2], [2, 2], [2, 5], [0, 5]], dtype=float
    ).T
    room = pra.Room.from_corners(
        l_corners, fs=16000, max_order=3, materials=pra.Material(0.2)
    )
    room.extrude(3.0, materials=pra.Material(0.2))
    room.add_source([1.0, 4.2, 1.5])
    room.add_microphone([5.2, 0.8, 1.5])
    room.image_source_model()

    src = room.sources[0]
    n_imgs = src.images.shape[1]
    assert n_imgs > 0

    # Compare against stateless Simulator on the exact same room
    sim = room.to_simulator()
    sim_paths = sim.compute_rir(
        [Source([1.0, 4.2, 1.5])], [Microphone([5.2, 0.8, 1.5])], return_paths=True
    ).ism_paths[0]
    assert sim_paths.n_images == n_imgs

    for i in range(n_imgs):
        seq = src.wall_sequence(i)
        assert isinstance(seq, list)
        assert len(seq) == int(src.orders[i])
        if src.orders[i] > 0:
            assert seq[-1] == int(src.walls[i])
        assert tuple(seq) == sim_paths.wall_sequence(i)

    # Slicing SoundSource (boolean mask & index array) preserves wall sequences
    order2_mask = src.orders == 2
    assert np.any(order2_mask)
    for sel in (order2_mask, np.flatnonzero(order2_mask)):
        sub = src[sel]
        assert sub.images.shape[1] == int(np.sum(order2_mask))
        for j in range(sub.images.shape[1]):
            seq_sub = sub.wall_sequence(j)
            assert len(seq_sub) == 2
            assert seq_sub[-1] == int(sub.walls[j])

    # 2. Legacy ShoeBox: order 0 -> [], order > 0 -> clear ValueError
    sb = pra.ShoeBox([5.0, 4.0, 3.0], fs=16000, max_order=2)
    sb.add_source([1.5, 1.5, 1.5])
    sb.add_microphone([3.5, 2.5, 1.5])
    sb.image_source_model()
    sb_src = sb.sources[0]
    idx0 = int(np.flatnonzero(sb_src.orders == 0)[0])
    idx1 = int(np.flatnonzero(sb_src.orders == 1)[0])
    assert sb_src.wall_sequence(idx0) == []
    with pytest.raises(ValueError, match="ShoeBox"):
        sb_src.wall_sequence(idx1)


def test_ism_paths_error_handling():
    # Non-convex L-room with 2 mics so at least one image is visible to mic 0 only
    l_corners = [[0, 0], [6, 0], [6, 2], [2, 2], [2, 5], [0, 5]]
    geo = RoomGeometry.from_footprint(
        l_corners, height=3.0, materials=pra.Material(0.2)
    )
    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=2))
    paths = sim.compute_rir(
        [Source([1.0, 4.2, 1.5])],
        [Microphone([1.0, 3.5, 1.5]), Microphone([5.2, 0.8, 1.5])],
        return_paths=True,
    ).ism_paths[0]

    # Direct path is visible to mic 0 but occluded for mic 1
    idx0 = int(np.flatnonzero(paths.orders == 0)[0])
    assert paths.visible_mics[0, idx0]
    assert not paths.visible_mics[1, idx0]
    with pytest.raises(ValueError, match="not visible"):
        paths.reconstruct_path(1, idx0)
    with pytest.raises(ValueError, match="not visible"):
        paths.wall_sequence(idx0, mic=1)

    # Index / type errors (including negative indices & keyword-only mic)
    with pytest.raises(IndexError):
        paths.reconstruct_path(2, idx0)
    with pytest.raises(IndexError):
        paths.reconstruct_path(-1, idx0)
    with pytest.raises(IndexError):
        paths.reconstruct_path(0, -1)
    with pytest.raises(IndexError):
        paths.reconstruct_path(0, paths.n_images)
    with pytest.raises(IndexError):
        paths.wall_sequence(-1)
    with pytest.raises(IndexError):
        paths.wall_sequence(idx0, mic=-1)
    with pytest.raises(TypeError):
        paths.wall_sequence(idx0, 0)  # mic must be keyword-only
    with pytest.raises(TypeError):
        paths.reconstruct_path(True, idx0)
    with pytest.raises(TypeError):
        paths.wall_sequence(False)
    with pytest.raises(ValueError, match="max_order"):
        paths.reconstruct_paths(0, max_order=-1)
    with pytest.raises(TypeError, match="max_order"):
        paths.reconstruct_paths(0, max_order=True)

    # ReflectionPath equality negative cases
    p_a = paths.reconstruct_path(0, idx0)
    assert p_a != object()
    other_idx = int(np.flatnonzero(paths.visible_mics[0] & (paths.orders > 0))[0])
    assert p_a != paths.reconstruct_path(0, other_idx)

    # Manually constructed ISMPaths without geometry context raises RuntimeError
    bare = ISMPaths(
        images=np.zeros((1, 3), dtype=np.float32),
        orders=np.array([1], dtype=np.int32),
        orders_xyz=np.array([[1, 0, 0]], dtype=np.int32),
        gen_walls=np.array([0], dtype=np.int32),
        attenuations=np.ones((1, 1), dtype=np.float32),
        visible_mics=np.ones((1, 1), dtype=bool),
        source_directions=np.zeros((1, 1, 3), dtype=np.float32),
    )
    with pytest.raises(RuntimeError, match="geometry"):
        bare.reconstruct_path(0, 0)
    with pytest.raises(RuntimeError, match="geometry"):
        bare.wall_sequence(0)


def test_oblique_slanted_walls_and_general_rand_ism():
    # Non-axis-aligned pentagonal footprint extruded along a slanted vector v_vec
    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False) + 0.37
    pent = np.column_stack([3.0 * np.cos(angles), 3.0 * np.sin(angles)])
    mats = [pra.Material(0.12 + 0.04 * i) for i in range(5)]
    geo = RoomGeometry.from_footprint(
        pent,
        height=3.2,
        materials=mats,
        floor_material=pra.Material(0.35),
        ceiling_material=pra.Material(0.41),
        v_vec=[0.2, -0.15, 1.0],
    )
    src = [Source([0.4, -0.3, 1.1])]
    mic = [Microphone([-0.5, 0.7, 1.8])]

    sim = Simulator(geo, fs=16000, ism=ISMConfig(max_order=2))
    paths = sim.compute_rir(src, mic, return_paths=True).ism_paths[0]
    rec = paths.reconstruct_paths(0)
    assert len(rec) > 10
    for p in rec:
        _assert_physical_path(p, geo, paths)
        for k in range(p.points.shape[0] - 1):
            mid = 0.5 * (p.points[k] + p.points[k + 1])
            assert geo.is_inside(mid, include_borders=True)

    # General 3D room with randomized ISM still reconstructs exact unperturbed bounces
    sim_rand = Simulator(
        geo, fs=16000, ism=ISMConfig(max_order=2, use_rand_ism=True, max_rand_disp=0.04)
    )
    paths_rand = sim_rand.compute_rir(src, mic, seed=123, return_paths=True).ism_paths[
        0
    ]
    for p in paths_rand.reconstruct_paths(0):
        _assert_physical_path(p, geo, paths_rand, check_image_dist=False)


def test_empty_and_order_zero_general_room():
    l_corners = [[0, 0], [6, 0], [6, 2], [2, 2], [2, 5], [0, 5]]
    geo = RoomGeometry.from_footprint(
        l_corners, height=3.0, materials=pra.Material(0.2)
    )
    sim0 = Simulator(geo, fs=16000, ism=ISMConfig(max_order=0))

    # 1. Occluded direct path at max_order=0 -> n_images == 0 (empty ISMResult)
    paths_empty = sim0.compute_rir(
        [Source([1.0, 4.2, 1.5])], [Microphone([5.2, 0.8, 1.5])], return_paths=True
    ).ism_paths[0]
    assert paths_empty.n_images == 0
    assert paths_empty.reconstruct_paths(0) == []
    with pytest.raises(IndexError, match="empty"):
        paths_empty.reconstruct_path(0, 0)
    with pytest.raises(IndexError, match="empty"):
        paths_empty.wall_sequence(0)

    # 2. Visible direct path at max_order=0 -> wall_seq_data is empty (size 0),
    # exercising the nullptr-guarded Eigen::Map path in C++!
    paths_vis0 = sim0.compute_rir(
        [Source([1.0, 4.2, 1.5])], [Microphone([1.0, 3.0, 1.5])], return_paths=True
    ).ism_paths[0]
    assert paths_vis0.n_images == 1
    assert paths_vis0.wall_sequence(0) == ()
    p0 = paths_vis0.reconstruct_path(0, 0)
    assert p0.order == 0
    assert np.isclose(p0.path_length, 1.2)


def test_multiband_hybrid_ism_rt_and_shoebox_edge_cases():
    # Multi-band materials + scattering in hybrid ISM+RT mode
    mb_mat = pra.Material(
        energy_absorption={
            "coeffs": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        },
        scattering=0.15,
    )
    geo_sb = ShoeBoxGeometry([5.0, 4.0, 3.0], materials=mb_mat)
    sim_hyb = Simulator(
        geo_sb,
        fs=16000,
        ism=ISMConfig(max_order=3),
        rt=RayTracingConfig(n_rays=200),
    )
    res = sim_hyb.compute_rir(
        [Source([1.2, 1.3, 1.1])],
        [Microphone([3.5, 2.6, 1.8]), Microphone([10.0, 10.0, 10.0])],  # mic 1 outside!
        seed=7,
        return_paths=True,
    )
    paths = res.ism_paths[0]

    # Outside mic has no visible paths
    assert paths.reconstruct_paths(1) == []
    with pytest.raises(ValueError, match="not visible"):
        paths.reconstruct_path(1, 0)
    with pytest.raises(ValueError, match="not visible"):
        paths.wall_sequence(0, mic=1)

    # Single-axis negative orders (-1,0,0), (-2,0,0), (-3,0,0) work with & without mic
    expected_neg = {
        -1: (0,),
        -2: (1, 0),
        -3: (0, 1, 0),
    }
    for px, exp_seq in expected_neg.items():
        idx = int(
            np.flatnonzero(
                (paths.orders_xyz[:, 0] == px)
                & (paths.orders_xyz[:, 1] == 0)
                & (paths.orders_xyz[:, 2] == 0)
            )[0]
        )
        assert paths.wall_sequence(idx) == exp_seq
        assert paths.wall_sequence(idx, mic=0) == exp_seq
        p = paths.reconstruct_path(0, idx)
        assert tuple(p.wall_indices.tolist()) == exp_seq
        _assert_physical_path(p, geo_sb, paths, check_attenuation=False)

    # Upper-wall boundary (both src and mic on x=Lx and z=Lz walls -> delta_x = delta_z = 0)
    sim_simple = Simulator(
        ShoeBoxGeometry([4.0, 3.0, 2.5], materials=pra.Material(0.2)),
        fs=16000,
        ism=ISMConfig(max_order=2),
    )
    paths_upper = sim_simple.compute_rir(
        [Source([4.0, 0.8, 2.5])], [Microphone([4.0, 2.2, 2.5])], return_paths=True
    ).ism_paths[0]
    for p in paths_upper.reconstruct_paths(0):
        assert np.all(np.isfinite(p.points))
        assert np.isclose(
            p.path_length,
            np.linalg.norm(paths_upper.images[p.image_index] - p.mic_position),
            atol=1e-4,
        )


def test_pickle_and_deepcopy_rir_result_with_paths():
    geometries = [
        ShoeBoxGeometry([5.0, 4.0, 3.0], materials=pra.Material(0.2)),
        RoomGeometry.from_footprint(
            [[0, 0], [5, 0], [5, 2], [2, 2], [2, 4], [0, 4]],
            height=3.0,
            materials=pra.Material(0.2),
        ),
        AnechoicGeometry(),
    ]
    for geo in geometries:
        sim = Simulator(
            geo,
            fs=16000,
            ism=ISMConfig(max_order=0 if geo.is_anechoic else 2),
        )
        res = sim.compute_rir(
            [Source([1.0, 1.0, 1.5])], [Microphone([1.5, 1.5, 1.5])], return_paths=True
        )
        # Touch lazy BVH/query cache before pickling to ensure lock/cpp_geo are excluded
        if not geo.is_anechoic:
            assert geo.is_inside([1.0, 1.0, 1.5])

        res_unpickled = pickle.loads(pickle.dumps(res))
        res_copied = copy.deepcopy(res)

        assert res_unpickled == res
        assert res_copied == res
        # Reconstructed paths match identically after unpickling & deepcopy
        ref_paths = res.ism_paths[0].reconstruct_paths(0)
        assert res_unpickled.ism_paths[0].reconstruct_paths(0) == ref_paths
        assert res_copied.ism_paths[0].reconstruct_paths(0) == ref_paths


def test_legacy_soundsource_repeated_ism_ordering_and_fallback():
    l_corners = np.array(
        [[0, 0], [6, 0], [6, 2], [2, 2], [2, 5], [0, 5]], dtype=float
    ).T
    room = pra.Room.from_corners(
        l_corners, fs=16000, max_order=2, materials=pra.Material(0.2)
    )
    room.extrude(3.0, materials=pra.Material(0.2))
    room.add_source([1.0, 4.2, 1.5])  # source 0: occluded direct path
    room.add_source([4.5, 1.0, 1.5])  # source 1: visible direct path
    room.add_microphone([5.2, 0.8, 1.5])
    room.image_source_model()

    # Re-run ISM (forcing recompute) to confirm C++ buffers are cleared cleanly
    room.simulator_state["ism_needed"] = True
    room.image_source_model()

    for s_idx in range(2):
        src = room.sources[s_idx]
        for i in range(src.images.shape[1]):
            seq = src.wall_sequence(i)
            assert len(seq) == int(src.orders[i])

    # Slicing with set_ordering("nearest") preserves exact wall sequences
    src1 = room.sources[1]
    ref_pt = np.array([5.2, 0.8, 1.5])
    src1.set_ordering("nearest", ref_point=ref_pt)
    sub = src1[:5]
    assert sub.images.shape[1] == 5
    for j in range(5):
        assert sub.wall_sequence(j) == src1.wall_sequence(int(src1.I[j]))

    # Type / bounds checks on legacy wall_sequence
    with pytest.raises(TypeError):
        src1.wall_sequence(True)
    with pytest.raises(IndexError):
        src1.wall_sequence(-1)
    with pytest.raises(IndexError):
        src1.wall_sequence(src1.images.shape[1])

    # Manually constructed SoundSource fallback with valid, cyclic, broken & OOB generators
    manual = pra.SoundSource(
        [1.0, 1.0, 1.0],
        images=np.zeros((3, 5), dtype=np.float32),
        orders=np.array([0, 1, 2, 2, 3], dtype=np.int32),
        walls=np.array([-1, 2, 4, 3, 1], dtype=np.int32),
        generators=np.array([-1, 0, 1, 3, 99], dtype=np.int32),
    )
    assert manual.wall_sequence(0) == []
    assert manual.wall_sequence(1) == [2]
    assert manual.wall_sequence(2) == [2, 4]
    with pytest.raises(ValueError):
        manual.wall_sequence(3)  # cyclic generator
    with pytest.raises(ValueError):
        manual.wall_sequence(4)  # out-of-bounds generator
