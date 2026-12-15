# Tests for 3D room geometry & mesh validation and outward-normal orientation.
import time

import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.simulation import (
    AnechoicGeometry,
    GeometryValidationReport,
    ISMConfig,
    Microphone,
    RayTracingConfig,
    RoomGeometry,
    ShoeBoxGeometry,
    Simulator,
    Source,
    orient_mesh,
    orient_walls,
    validate_mesh,
    validate_walls,
)


def _box_mesh(origin=(0.0, 0.0, 0.0), size=(4.0, 3.0, 2.0)):
    """Outward-wound 12-triangle axis-aligned box mesh."""
    ox, oy, oz = origin
    lx, ly, lz = size
    verts = np.array(
        [
            [ox, oy, oz],
            [ox + lx, oy, oz],
            [ox + lx, oy + ly, oz],
            [ox, oy + ly, oz],
            [ox, oy, oz + lz],
            [ox + lx, oy, oz + lz],
            [ox + lx, oy + ly, oz + lz],
            [ox, oy + ly, oz + lz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # bottom (-z)
            [0, 2, 1],
            [0, 3, 2],
            # top (+z)
            [4, 5, 6],
            [4, 6, 7],
            # front (-y)
            [0, 1, 5],
            [0, 5, 4],
            # back (+y)
            [2, 3, 7],
            [2, 7, 6],
            # left (-x)
            [0, 4, 7],
            [0, 7, 3],
            # right (+x)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _tetrahedron_mesh():
    """Outward-wound 4-triangle regular-ish tetrahedron (volume = 1/6)."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],  # z = 0 (-z)
            [0, 1, 3],  # y = 0 (-y)
            [0, 3, 2],  # x = 0 (-x)
            [1, 2, 3],  # x + y + z = 1 (+1,+1,+1)
        ],
        dtype=np.int32,
    )
    return verts, faces


def _box_polygon_walls(origin=(0.0, 0.0, 0.0), size=(4.0, 3.0, 2.0)):
    """Outward-wound 6-quad axis-aligned box walls."""
    ox, oy, oz = origin
    lx, ly, lz = size
    p000 = np.array([ox, oy, oz], dtype=np.float64)
    p100 = np.array([ox + lx, oy, oz], dtype=np.float64)
    p110 = np.array([ox + lx, oy + ly, oz], dtype=np.float64)
    p010 = np.array([ox, oy + ly, oz], dtype=np.float64)
    p001 = np.array([ox, oy, oz + lz], dtype=np.float64)
    p101 = np.array([ox + lx, oy, oz + lz], dtype=np.float64)
    p111 = np.array([ox + lx, oy + ly, oz + lz], dtype=np.float64)
    p011 = np.array([ox, oy + ly, oz + lz], dtype=np.float64)
    return [
        np.array([p000, p010, p110, p100]),  # bottom (-z)
        np.array([p001, p101, p111, p011]),  # top (+z)
        np.array([p000, p100, p101, p001]),  # front (-y)
        np.array([p110, p010, p011, p111]),  # back (+y)
        np.array([p000, p001, p011, p010]),  # left (-x)
        np.array([p100, p110, p111, p101]),  # right (+x)
    ]


def _subdivided_box_mesh(n_div=10):
    """Build a watertight outward-wound triangulated box with 12 * n_div**2 faces."""
    grid = np.linspace(0.0, 1.0, n_div + 1)
    verts_list = []
    faces_list = []
    vert_map = {}

    def _vid(ix, iy, iz):
        key = (ix, iy, iz)
        idx = vert_map.get(key)
        if idx is None:
            idx = len(verts_list)
            vert_map[key] = idx
            verts_list.append([grid[ix] * 5.0, grid[iy] * 4.0, grid[iz] * 3.0])
        return idx

    def _add_face_grid(fn, flip=False):
        for a in range(n_div):
            for b in range(n_div):
                v00 = fn(a, b)
                v10 = fn(a + 1, b)
                v11 = fn(a + 1, b + 1)
                v01 = fn(a, b + 1)
                if flip:
                    faces_list.append([v00, v11, v10])
                    faces_list.append([v00, v01, v11])
                else:
                    faces_list.append([v00, v10, v11])
                    faces_list.append([v00, v11, v01])

    _add_face_grid(lambda a, b: _vid(a, b, 0), flip=True)  # -z
    _add_face_grid(lambda a, b: _vid(a, b, n_div), flip=False)  # +z
    _add_face_grid(lambda a, b: _vid(a, 0, b), flip=False)  # -y
    _add_face_grid(lambda a, b: _vid(a, n_div, b), flip=True)  # +y
    _add_face_grid(lambda a, b: _vid(0, a, b), flip=True)  # -x
    _add_face_grid(lambda a, b: _vid(n_div, a, b), flip=False)  # +x

    return np.asarray(verts_list, dtype=np.float64), np.asarray(
        faces_list, dtype=np.int32
    )


def test_valid_geometries():
    # Cube mesh
    verts, faces = _box_mesh(size=(4.0, 3.0, 2.0))
    rep = validate_mesh(verts, faces)
    assert isinstance(rep, GeometryValidationReport)
    assert rep.is_valid
    assert rep.is_watertight
    assert rep.is_manifold
    assert rep.is_oriented_outward
    assert np.isclose(rep.volume, 24.0)
    assert rep.n_walls == 12
    assert rep.n_components == 1
    assert rep.n_boundary_edges == 0
    assert rep.n_non_manifold_edges == 0
    assert rep.inconsistent_edges == 0
    assert rep.inward_walls == ()
    assert rep.degenerate_walls == ()
    assert rep.duplicate_walls == ()
    assert rep.errors == ()

    # Tetrahedron mesh
    tv, tf = _tetrahedron_mesh()
    geo_tet = RoomGeometry.from_mesh(tv, tf)
    rep_tet = geo_tet.validate()
    assert rep_tet.is_valid
    assert np.isclose(rep_tet.volume, 1.0 / 6.0)

    # ShoeBoxGeometry & AnechoicGeometry O(1) validate & oriented
    sb = ShoeBoxGeometry([5.0, 4.0, 3.0])
    rep_sb = sb.validate()
    assert rep_sb.is_valid
    assert np.isclose(rep_sb.volume, 60.0)
    assert sb.oriented() is sb

    an = AnechoicGeometry()
    rep_an = an.validate()
    assert rep_an.is_valid
    assert rep_an.n_walls == 0
    assert an.oriented() is an

    # Non-convex L-shaped and U-shaped extruded polygon rooms
    l_corners = [[0, 0], [5, 0], [5, 2], [2, 2], [2, 4], [0, 4]]
    geo_l = RoomGeometry.from_floorplan(l_corners, height=3.0)
    rep_l = geo_l.validate()
    assert rep_l.is_valid
    assert np.isclose(rep_l.volume, (5 * 2 + 2 * 2) * 3.0)
    # Direct RoomGeometry(wall_corners, validate=True) on non-convex walls
    geo_l_direct = RoomGeometry(geo_l.wall_corners, validate=True)
    assert geo_l_direct.validate().is_valid

    u_corners = [
        [0, 0],
        [6, 0],
        [6, 5],
        [4, 5],
        [4, 2],
        [2, 2],
        [2, 5],
        [0, 5],
    ]
    geo_u = RoomGeometry.from_floorplan(u_corners, height=3.0)
    rep_u = geo_u.validate()
    assert rep_u.is_valid
    assert np.isclose(rep_u.volume, (6 * 5 - 2 * 3) * 3.0)


def test_translation_invariant_validation():
    # Far from the origin: signed volume must stay accurate (not swamped by cancellation).
    verts, faces = _box_mesh(origin=(1e5, -2e5, 3e5), size=(4.0, 3.0, 2.0))
    rep = validate_mesh(verts, faces)
    assert rep.is_valid
    assert np.isclose(rep.volume, 24.0, rtol=1e-9)

    geo = RoomGeometry.from_mesh(verts, faces)
    assert np.isclose(geo.volume, 24.0, rtol=1e-9)


def test_inward_mesh_detection_and_auto_orient():
    verts, faces = _box_mesh(size=(4.0, 3.0, 2.5))
    inward = faces[:, ::-1]

    rep = validate_mesh(verts, inward)
    assert not rep.is_valid
    assert rep.is_watertight
    assert rep.is_manifold
    assert not rep.is_oriented_outward
    assert np.isclose(rep.volume, -30.0)
    assert len(rep.inward_walls) == 12
    assert rep.inconsistent_edges == 0
    with pytest.raises(ValueError, match="inward-pointing"):
        rep.raise_if_invalid()

    # RoomGeometry.from_mesh rejects by default, fixes with auto_orient=True
    with pytest.raises(ValueError, match="inward-pointing"):
        RoomGeometry.from_mesh(verts, inward)

    geo_ref = RoomGeometry.from_mesh(verts, faces, materials=pra.Material(0.3, 0.1))
    geo_auto = RoomGeometry.from_mesh(
        verts, inward, materials=pra.Material(0.3, 0.1), auto_orient=True
    )
    assert geo_auto.validate().is_valid
    assert np.isclose(geo_auto.volume, 30.0)

    # Also test validate=False -> geo.oriented()
    geo_raw = RoomGeometry.from_mesh(
        verts, inward, materials=pra.Material(0.3, 0.1), validate=False
    )
    assert not geo_raw.validate().is_valid
    geo_fixed = geo_raw.oriented()
    assert geo_fixed.validate().is_valid
    assert np.isclose(geo_fixed.volume, 30.0)

    # ISM and RT RIRs from auto-oriented geometry match reference outward geometry
    src = [Source([1.0, 1.0, 1.0])]
    rcv = [Microphone([3.0, 2.0, 1.5])]
    sim_ref = Simulator(
        geo_ref, fs=16000, ism=ISMConfig(max_order=2), rt=RayTracingConfig(n_rays=500)
    )
    sim_auto = Simulator(
        geo_auto, fs=16000, ism=ISMConfig(max_order=2), rt=RayTracingConfig(n_rays=500)
    )
    r_ref = sim_ref.compute_rir(src, rcv, seed=42).rirs[0][0]
    r_auto = sim_auto.compute_rir(src, rcv, seed=42).rirs[0][0]
    assert np.allclose(r_ref, r_auto, atol=1e-5)

    # Legacy Room.from_mesh also rejects by default and supports auto_orient=True
    with pytest.raises(ValueError, match="inward-pointing"):
        pra.Room.from_mesh(verts, inward, fs=16000)

    room_auto = pra.Room.from_mesh(
        verts, inward, fs=16000, materials=pra.Material(0.3, 0.1), auto_orient=True
    )
    assert np.isclose(room_auto.get_volume(), 30.0)


def test_single_and_mixed_flipped_faces():
    verts, faces = _box_mesh(size=(4.0, 3.0, 2.0))

    # Flip a single face (index 5)
    f1 = faces.copy()
    f1[5] = f1[5, ::-1]
    rep1 = validate_mesh(verts, f1)
    assert not rep1.is_valid
    assert rep1.is_watertight
    assert rep1.is_manifold
    assert not rep1.is_oriented_outward
    assert rep1.inconsistent_edges == 3
    assert rep1.inward_walls == (5,)

    oriented1, flipped1 = orient_mesh(verts, f1)
    assert np.flatnonzero(flipped1).tolist() == [5]
    assert validate_mesh(verts, oriented1).is_valid

    # Flip a random subset of 7 faces
    rng = np.random.default_rng(123)
    flip_mask = rng.random(faces.shape[0]) < 0.5
    flip_mask[0] = True
    f_mixed = faces.copy()
    f_mixed[flip_mask] = f_mixed[flip_mask][:, ::-1]

    rep_m = validate_mesh(verts, f_mixed)
    assert not rep_m.is_valid
    assert set(rep_m.inward_walls) == set(np.flatnonzero(flip_mask).tolist())

    oriented_m, flipped_m = orient_mesh(verts, f_mixed)
    assert np.array_equal(flipped_m, flip_mask)
    assert validate_mesh(verts, oriented_m).is_valid


def test_unwelded_stl_exact_and_near_duplicate_vertices():
    verts, faces = _box_mesh(size=(5.0, 4.0, 3.0))
    # Unweld into 36 independent vertices (3 per triangle), like ASCII/binary STL.
    stl_verts = verts[faces.ravel()].copy()
    stl_faces = np.arange(stl_verts.shape[0], dtype=np.int32).reshape(-1, 3)

    # Exact unwelded outward mesh
    rep = validate_mesh(stl_verts, stl_faces)
    assert rep.is_valid
    assert rep.is_watertight
    assert np.isclose(rep.volume, 60.0)

    # Unwelded inward mesh -> auto_orient works
    geo = RoomGeometry.from_mesh(stl_verts, stl_faces[:, ::-1], auto_orient=True)
    assert geo.validate().is_valid
    assert np.isclose(geo.volume, 60.0)

    # Add tiny float32-like jitter (< tol=1e-5) to unwelded vertices
    rng = np.random.default_rng(7)
    noisy_verts = stl_verts + rng.uniform(-1e-7, 1e-7, size=stl_verts.shape)
    rep_noisy = validate_mesh(noisy_verts, stl_faces, tol=1e-5)
    assert rep_noisy.is_valid
    assert rep_noisy.is_watertight

    # Same jitter fails if tol is tightened below the gap
    rep_tight = validate_mesh(noisy_verts, stl_faces, tol=1e-9)
    assert not rep_tight.is_watertight
    assert rep_tight.n_boundary_edges > 0


def test_open_mesh_detection():
    verts, faces = _box_mesh()
    open_faces = faces[:-1]  # remove 1 triangle -> 3 open boundary edges

    rep = validate_mesh(verts, open_faces)
    assert not rep.is_valid
    assert not rep.is_watertight
    assert rep.n_boundary_edges == 3
    assert any("not watertight" in e for e in rep.errors)

    with pytest.raises(ValueError, match="not watertight"):
        RoomGeometry.from_mesh(verts, open_faces)

    # check_watertight=False allows open mesh when faces are otherwise clean
    rep_relaxed = validate_mesh(verts, open_faces, check_watertight=False)
    assert rep_relaxed.is_valid
    assert not rep_relaxed.is_watertight


def test_non_manifold_mesh_detection():
    verts, faces = _box_mesh()
    # Add an extra triangle fin sharing edge (0, 1) -> 3 incident faces on (0, 1)
    extra_vert = np.array([[2.0, -1.0, 0.0]], dtype=np.float64)
    nm_verts = np.vstack([verts, extra_vert])
    nm_faces = np.vstack([faces, np.array([[0, 1, 8]], dtype=np.int32)])

    rep = validate_mesh(nm_verts, nm_faces)
    assert not rep.is_valid
    assert not rep.is_manifold
    assert rep.n_non_manifold_edges >= 1
    assert any("non-manifold" in e for e in rep.errors)


def test_degenerate_and_duplicate_faces():
    verts, faces = _box_mesh()

    # 1. Repeated vertex index on an extra face
    f_rep_idx = np.vstack([faces, np.array([[0, 1, 1]], dtype=np.int32)])
    rep_idx = validate_mesh(verts, f_rep_idx)
    assert not rep_idx.is_valid
    assert 12 in rep_idx.degenerate_walls

    # 2. Zero-area collinear triangle
    col_vert = np.array([[2.0, 0.0, 0.0]], dtype=np.float64)  # midpoint of 0 and 1
    v_col = np.vstack([verts, col_vert])
    f_col = np.vstack([faces, np.array([[0, 8, 1]], dtype=np.int32)])
    rep_col = validate_mesh(v_col, f_col)
    assert not rep_col.is_valid
    assert 12 in rep_col.degenerate_walls

    # 3. Duplicate face (same winding and opposite winding)
    f_dup_same = np.vstack([faces, faces[0:1]])
    rep_dup_same = validate_mesh(verts, f_dup_same)
    assert not rep_dup_same.is_valid
    assert (0, 12) in rep_dup_same.duplicate_walls

    f_dup_opp = np.vstack([faces, faces[0:1, ::-1]])
    rep_dup_opp = validate_mesh(verts, f_dup_opp)
    assert not rep_dup_opp.is_valid
    assert (0, 12) in rep_dup_opp.duplicate_walls


def test_non_planar_polygon_wall():
    walls = _box_polygon_walls()
    # Twist one corner of the top wall out of plane by 5 cm
    walls[1] = walls[1].copy()
    walls[1][0, 2] += 0.05

    rep = validate_walls(walls)
    assert not rep.is_valid
    assert 1 in rep.non_planar_walls
    assert any("non-planar" in e for e in rep.errors)

    with pytest.raises(ValueError, match="non-planar"):
        RoomGeometry(walls, validate=True)

    # Small warp (4e-6 m -> slab thickness 2e-6 m) passes tol=1e-5 but fails tol=1e-6
    walls_tiny = _box_polygon_walls()
    walls_tiny[1] = walls_tiny[1].copy()
    walls_tiny[1][0, 2] += 4e-6
    assert validate_walls(walls_tiny, tol=1e-5).non_planar_walls == ()
    assert 1 in validate_walls(walls_tiny, tol=1e-6).non_planar_walls


def test_polygon_walls_t_junction_validation_and_orientation():
    walls = _box_polygon_walls(size=(4.0, 3.0, 2.0))
    # Split the front wall (index 2, y=0) into two coplanar half-walls along x=2.0.
    # This creates T-junctions on the bottom (y=0) and top (y=0) edges!
    left_half = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 2.0], [0.0, 0.0, 2.0]]
    )
    right_half = np.array(
        [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 2.0], [2.0, 0.0, 2.0]]
    )
    t_walls = [walls[0], walls[1], left_half, right_half, walls[3], walls[4], walls[5]]

    rep = validate_walls(t_walls)
    assert rep.is_valid
    assert rep.is_watertight
    assert rep.is_oriented_outward
    assert np.isclose(rep.volume, 24.0)
    assert any("T-junction" in w for w in rep.warnings)

    # Flip one of the split walls -> detected via BVH ray-parity and fixed by orient_walls / oriented()
    t_walls_bad = list(t_walls)
    t_walls_bad[3] = t_walls_bad[3][::-1].copy()
    rep_bad = validate_walls(t_walls_bad)
    assert not rep_bad.is_valid
    assert 3 in rep_bad.inward_walls

    fixed_walls, flipped = orient_walls(t_walls_bad)
    assert np.flatnonzero(flipped).tolist() == [3]
    assert validate_walls(fixed_walls).is_valid

    geo_bad = RoomGeometry(t_walls_bad, validate=False)
    geo_fixed = geo_bad.oriented()
    assert geo_fixed.validate().is_valid
    assert np.isclose(geo_fixed.volume, 24.0)


def test_multi_shell_room_with_floating_and_floor_resting_obstacle():
    # Case 1: Outer room [0,6]x[0,5]x[0,3] (V=90) + floating inner obstacle [2,3]x[2,3]x[1,2] (V=1).
    v_out, f_out = _box_mesh(origin=(0.0, 0.0, 0.0), size=(6.0, 5.0, 3.0))
    v_in, f_in = _box_mesh(origin=(2.0, 2.0, 1.0), size=(1.0, 1.0, 1.0))

    verts = np.vstack([v_out, v_in])
    # Both start outward-wound: inner obstacle has wrong orientation for an air cavity!
    faces_both_outward = np.vstack([f_out, f_in + v_out.shape[0]])

    rep_bad = validate_mesh(verts, faces_both_outward)
    assert not rep_bad.is_valid
    assert rep_bad.n_components == 2
    assert len(rep_bad.inward_walls) == 12
    assert set(rep_bad.inward_walls) == set(range(12, 24))

    # auto_orient flips the inner obstacle inward (normals point away from air, V_inner = -1)
    geo = RoomGeometry.from_mesh(verts, faces_both_outward, auto_orient=True)
    rep_ok = geo.validate()
    assert rep_ok.is_valid
    assert rep_ok.n_components == 2
    assert np.isclose(rep_ok.volume, 89.0)
    assert geo.is_inside([1.0, 1.0, 1.5])
    assert not geo.is_inside([2.5, 2.5, 1.5])  # inside solid obstacle!

    # Also test when outer shell is inverted AND inner obstacle is outward
    faces_outer_in = np.vstack([f_out[:, ::-1], f_in + v_out.shape[0]])
    geo2 = RoomGeometry.from_mesh(verts, faces_outer_in, auto_orient=True)
    assert geo2.validate().is_valid
    assert np.isclose(geo2.volume, 89.0)

    # Case 2: Inner pillar resting flush on the floor (z = 0, coplanar with outer floor!)
    v_pil, f_pil = _box_mesh(origin=(2.0, 2.0, 0.0), size=(1.0, 1.0, 2.0))
    verts_pil = np.vstack([v_out, v_pil])
    faces_pil = np.vstack([f_out, f_pil + v_out.shape[0]])
    geo_pil = RoomGeometry.from_mesh(verts_pil, faces_pil, auto_orient=True)
    rep_pil = geo_pil.validate()
    assert rep_pil.is_valid
    assert rep_pil.n_components == 2
    assert np.isclose(rep_pil.volume, 88.0)
    assert geo_pil.is_inside([1.0, 1.0, 1.0])
    assert not geo_pil.is_inside([2.5, 2.5, 1.0])


def test_non_orientable_mobius_strip():
    # Build a triangulated Mobius strip (non-orientable manifold with boundary).
    n = 12
    u = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    v_vals = [-0.3, 0.3]
    verts = []
    for ui in u:
        for vi in v_vals:
            x = (1.0 + vi * np.cos(0.5 * ui)) * np.cos(ui)
            y = (1.0 + vi * np.cos(0.5 * ui)) * np.sin(ui)
            z = vi * np.sin(0.5 * ui)
            verts.append([x, y, z])
    verts = np.asarray(verts, dtype=np.float64)

    faces = []
    for i in range(n):
        a0 = 2 * i
        a1 = 2 * i + 1
        if i < n - 1:
            b0 = 2 * (i + 1)
            b1 = 2 * (i + 1) + 1
        else:
            # Half-twist seam connecting end back to start
            b0 = 1
            b1 = 0
        faces.append([a0, b0, b1])
        faces.append([a0, b1, a1])
    faces = np.asarray(faces, dtype=np.int32)

    rep = validate_mesh(verts, faces, check_watertight=False)
    assert not rep.is_valid
    assert not rep.is_oriented_outward
    assert any("non-orientable" in e for e in rep.errors)
    # Must not give contradictory auto_orient=True advice on a non-orientable surface.
    assert not any("auto_orient=True" in e for e in rep.errors)

    with pytest.raises(ValueError, match="non-orientable"):
        orient_mesh(verts, faces)

    # Same non-orientable strip as polygon walls: orient_walls must raise too.
    mobius_walls = [verts[f] for f in faces]
    with pytest.raises(ValueError, match="non-orientable"):
        orient_walls(mobius_walls)


def test_multi_shell_central_obstacle_3_levels_and_disjoint_rooms():
    # 1. Central obstacle overlapping outer shell's midpoint probe (4.0, 1.667, 1.5).
    v_out, f_out = _box_mesh(origin=(0.0, 0.0, 0.0), size=(6.0, 5.0, 3.0))
    v_ctr, f_ctr = _box_mesh(origin=(1.0, 1.0, 0.5), size=(4.0, 3.0, 2.0))
    verts = np.vstack([v_out, v_ctr])

    # Already-valid room (outer outward V=+90, inner inward V=-24, net=+66)
    faces_valid = np.vstack([f_out, f_ctr[:, ::-1] + v_out.shape[0]])
    rep_valid = validate_mesh(verts, faces_valid)
    assert rep_valid.is_valid
    assert rep_valid.is_oriented_outward
    assert rep_valid.n_components == 2
    assert np.isclose(rep_valid.volume, 66.0)

    # Both outward -> auto_orient must flip ONLY the inner obstacle (not outer!)
    faces_both_out = np.vstack([f_out, f_ctr + v_out.shape[0]])
    geo = RoomGeometry.from_mesh(verts, faces_both_out, auto_orient=True)
    assert geo.validate().is_valid
    assert np.isclose(geo.volume, 66.0)
    assert geo.is_inside([0.5, 0.5, 1.5])
    assert not geo.is_inside([3.0, 2.5, 1.5])

    # 2. Three-level nested shells: outer [0,10]^3 (V=1000) > mid [2,8]^3 (V=216) > inner [4,6]^3 (V=8)
    v0, f0 = _box_mesh(origin=(0.0, 0.0, 0.0), size=(10.0, 10.0, 10.0))
    v1, f1 = _box_mesh(origin=(2.0, 2.0, 2.0), size=(6.0, 6.0, 6.0))
    v2, f2 = _box_mesh(origin=(4.0, 4.0, 4.0), size=(2.0, 2.0, 2.0))
    v_3 = np.vstack([v0, v1, v2])
    # Scramble all 3 shells (invert outer, keep mid outward, invert inner)
    f_3 = np.vstack([f0[:, ::-1], f1 + 8, f2[:, ::-1] + 16])
    geo_3 = RoomGeometry.from_mesh(v_3, f_3, auto_orient=True)
    rep_3 = geo_3.validate()
    assert rep_3.is_valid
    assert rep_3.n_components == 3
    assert np.isclose(rep_3.volume, 1000.0 - 216.0 + 8.0)

    # 3. Two disjoint side-by-side rooms (both depth 0 -> both outward)
    va, fa = _box_mesh(origin=(0.0, 0.0, 0.0), size=(2.0, 2.0, 2.0))
    vb, fb = _box_mesh(origin=(4.0, 0.0, 0.0), size=(2.0, 2.0, 2.0))
    v_disj = np.vstack([va, vb])
    f_disj = np.vstack([fa[:, ::-1], fb[:, ::-1] + 8])
    geo_disj = RoomGeometry.from_mesh(v_disj, f_disj, auto_orient=True)
    rep_disj = geo_disj.validate()
    assert rep_disj.is_valid
    assert rep_disj.n_components == 2
    assert np.isclose(rep_disj.volume, 16.0)


def test_multi_shell_polygon_walls_floor_resting_and_central_obstacle():
    # Outer polygon room [0,6]x[0,5]x[0,3] + floor-resting polygon pillar [2,3]x[2,3]x[0,2]
    outer_w = _box_polygon_walls(origin=(0.0, 0.0, 0.0), size=(6.0, 5.0, 3.0))
    pillar_w = _box_polygon_walls(origin=(2.0, 2.0, 0.0), size=(1.0, 1.0, 2.0))
    both_outward = outer_w + pillar_w

    rep_bad = validate_walls(both_outward)
    assert not rep_bad.is_valid
    assert rep_bad.n_components == 2
    assert set(rep_bad.inward_walls) == set(range(6, 12))

    fixed_w, flipped = orient_walls(both_outward)
    assert np.flatnonzero(flipped).tolist() == list(range(6, 12))
    rep_ok = validate_walls(fixed_w)
    assert rep_ok.is_valid
    assert rep_ok.inconsistent_edges == 0
    assert np.isclose(rep_ok.volume, 90.0 - 2.0)

    # Central polygon obstacle overlapping outer midpoint
    central_w = _box_polygon_walls(origin=(1.0, 1.0, 0.5), size=(4.0, 3.0, 2.0))
    fixed_c, flipped_c = orient_walls(outer_w + central_w)
    assert np.flatnonzero(flipped_c).tolist() == list(range(6, 12))
    rep_c = validate_walls(fixed_c)
    assert rep_c.is_valid
    assert np.isclose(rep_c.volume, 66.0)


def test_non_convex_polygon_t_junction_bvh_and_translated_walls():
    # L-shaped extruded room with a split side wall (T-junction) forcing BVH parity
    # on non-convex floor and ceiling polygons (exercises 2D ear-finding).
    l_corners = [[0, 0], [5, 0], [5, 2], [2, 2], [2, 4], [0, 4]]
    geo_l = RoomGeometry.from_floorplan(l_corners, height=3.0)
    walls = list(geo_l.wall_corners)
    # Wall 0 runs from (0,0) to (5,0); split it at x=2.5 into two half-walls.
    w0_a = np.array([[0, 0, 0], [2.5, 0, 0], [2.5, 0, 3], [0, 0, 3]], dtype=np.float64)
    w0_b = np.array([[2.5, 0, 0], [5, 0, 0], [5, 0, 3], [2.5, 0, 3]], dtype=np.float64)
    l_t_walls = [w0_a, w0_b] + walls[1:]
    assert validate_walls(l_t_walls).is_valid

    # Flip the non-convex floor (index -2) and ceiling (index -1)
    l_t_bad = list(l_t_walls)
    l_t_bad[-2] = l_t_bad[-2][::-1].copy()
    l_t_bad[-1] = l_t_bad[-1][::-1].copy()
    rep_bad = validate_walls(l_t_bad)
    assert not rep_bad.is_valid
    assert set(rep_bad.inward_walls) == {len(l_t_bad) - 2, len(l_t_bad) - 1}

    fixed_l, flipped_l = orient_walls(l_t_bad)
    assert set(np.flatnonzero(flipped_l).tolist()) == {
        len(l_t_bad) - 2,
        len(l_t_bad) - 1,
    }
    assert validate_walls(fixed_l).is_valid

    # Translated T-junction box far from origin (1e5 m): BVH re-centering must avoid float32 collapse.
    shift = np.array([1e5, -2e5, 3e5], dtype=np.float64)
    box_w = _box_polygon_walls(origin=(0.0, 0.0, 0.0), size=(4.0, 3.0, 2.0))
    left_half = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2]], dtype=np.float64)
    right_half = np.array(
        [[2, 0, 0], [4, 0, 0], [4, 0, 2], [2, 0, 2]], dtype=np.float64
    )
    t_shifted = [
        w + shift[None, :]
        for w in [
            box_w[0],
            box_w[1],
            left_half,
            right_half,
            box_w[3],
            box_w[4],
            box_w[5],
        ]
    ]
    assert validate_walls(t_shifted).is_valid

    t_shifted_bad = list(t_shifted)
    t_shifted_bad[3] = t_shifted_bad[3][::-1].copy()
    rep_sb = validate_walls(t_shifted_bad)
    assert not rep_sb.is_valid
    assert 3 in rep_sb.inward_walls
    fixed_s, flipped_s = orient_walls(t_shifted_bad)
    assert np.flatnonzero(flipped_s).tolist() == [3]
    assert validate_walls(fixed_s).is_valid


def test_open_inward_mesh_and_walls_consistency():
    # Open mesh (missing 1 triangle) with ALL remaining triangles inward-wound.
    verts, faces = _box_mesh(size=(4.0, 3.0, 2.0))
    open_inward = faces[:-1, ::-1]

    rep = validate_mesh(verts, open_inward, check_watertight=False, check_normals=True)
    assert not rep.is_valid
    assert not rep.is_oriented_outward
    assert len(rep.inward_walls) == 11

    oriented, flipped = orient_mesh(verts, open_inward)
    assert np.all(flipped)
    rep_after = validate_mesh(
        verts, oriented, check_watertight=False, check_normals=True
    )
    assert rep_after.is_valid
    assert rep_after.is_oriented_outward

    # Open polygon wall set (missing 1 wall) with all 5 walls inward-wound.
    open_walls_in = [w[::-1].copy() for w in _box_polygon_walls()[:-1]]
    rep_w = validate_walls(open_walls_in, check_watertight=False, check_normals=True)
    assert not rep_w.is_valid
    assert not rep_w.is_oriented_outward
    assert len(rep_w.inward_walls) == 5

    fixed_w, flipped_w = orient_walls(open_walls_in)
    assert np.all(flipped_w)
    assert validate_walls(fixed_w, check_watertight=False, check_normals=True).is_valid


def test_closed_non_manifold_mesh_bvh_fallback():
    # Two closed boxes sharing a single edge along (x=2, y=2, z in [0,2]):
    # closed (n_boundary == 0) but non-manifold (4 faces meet on the shared edge).
    v1, f1 = _box_mesh(origin=(0.0, 0.0, 0.0), size=(2.0, 2.0, 2.0))
    v2, f2 = _box_mesh(origin=(2.0, 2.0, 0.0), size=(2.0, 2.0, 2.0))
    verts = np.vstack([v1, v2])
    # Flip 2 faces on the second box -> BVH fallback must detect & orient them.
    f2_bad = f2.copy()
    f2_bad[0] = f2_bad[0, ::-1]
    f2_bad[5] = f2_bad[5, ::-1]
    faces = np.vstack([f1, f2_bad + v1.shape[0]])

    rep = validate_mesh(verts, faces, check_watertight=False, check_normals=True)
    assert not rep.is_manifold
    assert rep.is_watertight
    assert not rep.is_valid
    assert {12, 17}.issubset(set(rep.inward_walls))

    oriented, flipped = orient_mesh(verts, faces)
    assert flipped[12] and flipped[17]
    rep_ok = validate_mesh(verts, oriented, check_watertight=False, check_normals=True)
    assert rep_ok.is_valid
    assert rep_ok.is_oriented_outward


def test_non_manifold_and_partial_t_junctions():
    walls = _box_polygon_walls(size=(4.0, 3.0, 2.0))
    left_half = np.array([[0, 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2]], dtype=np.float64)
    right_half = np.array(
        [[2, 0, 0], [4, 0, 0], [4, 0, 2], [2, 0, 2]], dtype=np.float64
    )

    # 1. Partial T-junction (missing right_half -> open gap!)
    partial = [walls[0], walls[1], left_half, walls[3], walls[4], walls[5]]
    rep_part = validate_walls(partial)
    assert not rep_part.is_valid
    assert not rep_part.is_watertight
    assert rep_part.n_boundary_edges >= 1

    # 2. Non-manifold T-junction (extra fin attached along the split edge (0,0,0)-(2,0,0))
    fin = np.array([[0, 0, 0], [2, 0, 0], [1, -1, 0]], dtype=np.float64)
    nm_t = [
        walls[0],
        walls[1],
        left_half,
        right_half,
        walls[3],
        walls[4],
        walls[5],
        fin,
    ]
    rep_nm = validate_walls(nm_t)
    assert not rep_nm.is_valid
    assert not rep_nm.is_manifold
    assert rep_nm.n_non_manifold_edges >= 1


def test_check_normals_false_and_degenerate_component_count():
    # 1. check_normals=False does not lie about is_oriented_outward on inverted inner shell
    v_out, f_out = _box_mesh(origin=(0.0, 0.0, 0.0), size=(6.0, 5.0, 3.0))
    v_in, f_in = _box_mesh(origin=(2.0, 2.0, 1.0), size=(1.0, 1.0, 1.0))
    verts = np.vstack([v_out, v_in])
    faces_bad_inner = np.vstack([f_out, f_in + v_out.shape[0]])

    rep_no_n = validate_mesh(verts, faces_bad_inner, check_normals=False)
    assert rep_no_n.is_valid  # normals check was disabled
    assert not rep_no_n.is_oriented_outward  # still reports honest orientation

    # 2. Degenerate face must NOT inflate n_components or trigger multi-component warning
    v_box, f_box = _box_mesh()
    f_with_degen = np.vstack([f_box, np.array([[0, 1, 1]], dtype=np.int32)])
    rep_deg = validate_mesh(v_box, f_with_degen)
    assert not rep_deg.is_valid
    assert rep_deg.n_components == 1
    assert not any("disconnected" in w for w in rep_deg.warnings)

    # 3. Tolerance-collapsed slender triangle in validate_walls is flagged degenerate
    walls = _box_polygon_walls()
    slender = np.array(
        [[0.0, 0.0, 0.0], [5e-6, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64
    )
    rep_slender = validate_walls(walls + [slender], tol=1e-5)
    assert not rep_slender.is_valid
    assert 6 in rep_slender.degenerate_walls


def test_tol_validation_and_constructor_edge_cases():
    verts, faces = _box_mesh()
    walls = _box_polygon_walls()

    # tol=0.0 is valid on exact meshes
    assert validate_mesh(verts, faces, tol=0.0).is_valid
    assert validate_walls(walls, tol=0.0).is_valid

    # Invalid tol values rejected across all entrypoints
    for bad_tol in (-1e-5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="tol"):
            validate_mesh(verts, faces, tol=bad_tol)
        with pytest.raises(ValueError, match="tol"):
            orient_mesh(verts, faces, tol=bad_tol)
        with pytest.raises(ValueError, match="tol"):
            validate_walls(walls, tol=bad_tol)
        with pytest.raises(ValueError, match="tol"):
            orient_walls(walls, tol=bad_tol)
        with pytest.raises(ValueError, match="tol"):
            ShoeBoxGeometry([4.0, 3.0, 2.0]).validate(tol=bad_tol)
        with pytest.raises(ValueError, match="tol"):
            AnechoicGeometry().validate(tol=bad_tol)

    # RoomGeometry.oriented() returns self when already outward (both mesh & polygon)
    geo_m = RoomGeometry.from_mesh(verts, faces)
    assert geo_m.oriented() is geo_m
    geo_p = RoomGeometry(walls)
    assert geo_p.oriented() is geo_p

    # RoomGeometry.from_walls(..., validate=True) & Room.from_mesh(..., validate=False)
    room_raw = pra.Room.from_mesh(verts, faces[:, ::-1], fs=16000, validate=False)
    assert room_raw.get_volume() < 0.0
    with pytest.raises(ValueError, match="inward-pointing"):
        RoomGeometry.from_walls(room_raw.walls, validate=True)

    # RoomGeometry.from_floorplan rejects duplicate consecutive vertices
    with pytest.raises(ValueError, match="duplicate consecutive"):
        RoomGeometry.from_floorplan(
            [[0.0, 0.0], [4.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]], height=2.5
        )


def test_input_validation_errors():
    verts, faces = _box_mesh()

    # Non-finite vertices
    bad_v = verts.copy()
    bad_v[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_mesh(bad_v, faces)
    with pytest.raises(ValueError, match="finite"):
        orient_mesh(bad_v, faces)

    # Non-integer faces
    with pytest.raises(ValueError, match="integer"):
        validate_mesh(verts, faces.astype(np.float64))
    with pytest.raises(ValueError, match="integer"):
        orient_mesh(verts, faces.astype(np.float64))

    # Out-of-range face index
    bad_f = faces.copy()
    bad_f[0, 0] = 99
    with pytest.raises(ValueError, match="out-of-range"):
        validate_mesh(verts, bad_f)
    with pytest.raises(ValueError, match="out-of-range"):
        orient_mesh(verts, bad_f)

    # Fewer than 4 faces / walls
    with pytest.raises(ValueError, match="n_faces >= 4"):
        validate_mesh(verts, faces[:3])
    with pytest.raises(ValueError, match="at least 4 walls"):
        validate_walls(_box_polygon_walls()[:3])


def test_large_mesh_performance():
    # 12 * 16^2 = 3072 triangles: O(F) validation + auto-orientation should be fast.
    verts, faces = _subdivided_box_mesh(n_div=16)
    assert faces.shape[0] == 3072

    rng = np.random.default_rng(99)
    flip_mask = rng.random(faces.shape[0]) < 0.5
    scrambled = faces.copy()
    scrambled[flip_mask] = scrambled[flip_mask][:, ::-1]

    t0 = time.perf_counter()
    oriented, flipped = orient_mesh(verts, scrambled)
    rep = validate_mesh(verts, oriented)
    elapsed = time.perf_counter() - t0

    assert rep.is_valid
    assert np.isclose(rep.volume, 60.0)
    assert np.array_equal(flipped, flip_mask)
    assert elapsed < 1.0, f"Validation + orientation took too long: {elapsed:.3f}s"
