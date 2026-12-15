import numpy as np
import pytest

import pyroomacoustics as pra


def _make_box_mesh(lx=3.0, ly=4.0, lz=5.0):
    """Return (vertices, faces) for a closed axis-aligned box with outward normals."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [lx, 0.0, 0.0],  # 1
            [lx, ly, 0.0],  # 2
            [0.0, ly, 0.0],  # 3
            [0.0, 0.0, lz],  # 4
            [lx, 0.0, lz],  # 5
            [lx, ly, lz],  # 6
            [0.0, ly, lz],  # 7
        ],
        dtype=np.float32,
    )
    # Two triangles per face, CCW when viewed from outside (outward normals)
    faces = np.array(
        [
            # floor (z = 0, normal -z)
            [0, 3, 2],
            [0, 2, 1],
            # ceiling (z = lz, normal +z)
            [4, 5, 6],
            [4, 6, 7],
            # south (y = 0, normal -y)
            [0, 1, 5],
            [0, 5, 4],
            # north (y = ly, normal +y)
            [3, 7, 6],
            [3, 6, 2],
            # west (x = 0, normal -x)
            [0, 4, 7],
            [0, 7, 3],
            # east (x = lx, normal +x)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def _make_u_room_3d(
    height=3.0, absorption=0.2, scattering=0.1, max_order=2, ray_tracing=False
):
    """Create a 3D extruded non-convex U-shaped room."""
    corners = np.array(
        [
            [0, 5, 5, 3, 3, 2, 2, 0],
            [0, 0, 5, 5, 2, 2, 5, 5],
        ],
        dtype=float,
    )
    mat = pra.Material(energy_absorption=absorption, scattering=scattering)
    room = pra.Room.from_corners(
        corners,
        fs=16000,
        materials=mat,
        max_order=max_order,
        ray_tracing=ray_tracing,
    )
    room.extrude(height, materials=mat)
    return room


def test_triangulate_non_convex_walls():
    """Ear-clipping triangulation must preserve area and stay inside non-convex walls."""
    room = _make_u_room_3d()
    vertices, faces, face_to_wall = pra.libroom.triangulate_walls(room.walls)

    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert face_to_wall.shape == (faces.shape[0],)

    for wall_idx, wall in enumerate(room.walls):
        wall_faces = faces[face_to_wall == wall_idx]
        n_corners = wall.corners.shape[1]
        assert wall_faces.shape[0] == n_corners - 2

        # Sum of unsigned triangle areas must equal the exact polygon area.
        tri_verts = vertices[wall_faces]  # (n_tris, 3, 3)
        e1 = tri_verts[:, 1] - tri_verts[:, 0]
        e2 = tri_verts[:, 2] - tri_verts[:, 0]
        tri_area_sum = 0.5 * np.sum(np.linalg.norm(np.cross(e1, e2), axis=1))
        assert np.isclose(tri_area_sum, wall.area(), rtol=1e-4, atol=1e-4)

        # Every triangle centroid must lie strictly inside the 2D wall polygon.
        centroids_3d = np.mean(tri_verts, axis=1)  # (n_tris, 3)
        for c3 in centroids_3d:
            c2 = wall.basis.T @ (c3 - wall.origin)
            assert pra.libroom.is_inside_2d_polygon(c2, wall.flat_corners) >= 0


def test_non_convex_3d_u_room_ism_visibility():
    """3D extruded U-room ISM visibility must match expected obstruction behavior."""
    room = _make_u_room_3d(height=4.0, absorption=0.2, scattering=0.0, max_order=2)
    room.add_source([1.0, 4.0, 2.0])
    mics = pra.MicrophoneArray(
        np.array(
            [
                [4.0, 2.5, 2.5],  # x: opposite arm, middle, outside cutout
                [4.0, 1.0, 4.0],  # y
                [2.0, 2.0, 2.0],  # z
            ]
        ),
        room.fs,
    )
    room.add_microphone_array(mics)
    room.image_source_model()

    vis = room.visibility[0]
    orders = room.sources[0].orders

    # Direct path (order 0):
    direct_idx = np.where(orders == 0)[0]
    assert len(direct_idx) == 1
    d = direct_idx[0]
    assert vis[0, d] == 0  # opposite arm is obstructed
    assert vis[1, d] == 1  # middle has line of sight
    assert vis[2, d] == 0  # cutout point is outside the room / obstructed

    # Outside microphone should see no image sources at all.
    assert np.all(vis[2] == 0)
    # Middle microphone should see direct path and multiple reflections.
    assert np.sum(vis[1]) > 5


def test_non_convex_3d_u_room_ray_tracing_and_contains():
    """Ray tracing with scattering and contains() must work on non-convex 3D rooms."""
    pra.random.seed(0)
    room = _make_u_room_3d(
        height=3.0, absorption=0.25, scattering=0.2, max_order=1, ray_tracing=True
    )
    room.add_source([1.0, 4.0, 1.5])
    room.add_microphone([4.0, 4.0, 1.5])
    room.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=1.0)
    room.compute_rir()

    rir = room.rir[0][0]
    assert len(rir) > 0
    assert np.all(np.isfinite(rir))
    assert np.max(np.abs(rir)) > 0.0

    # Verify BVH-accelerated contains()
    assert room.room_engine.contains([1.0, 4.0, 1.5])
    assert room.room_engine.contains([2.5, 1.0, 1.5])
    assert room.room_engine.contains([4.0, 4.0, 1.5])
    assert not room.room_engine.contains([2.5, 4.0, 1.5])  # concave cutout
    assert not room.room_engine.contains([-1.0, 1.0, 1.5])  # outside bbox
    assert not room.room_engine.contains([1.0, 1.0, 5.0])  # above ceiling


def test_next_wall_hit_finite_segment_and_degenerate():
    """next_wall_hit must respect the finite segment [start, end] and handle start == end."""
    vertices, faces = _make_box_mesh(4.0, 4.0, 4.0)
    room = pra.Room.from_mesh(vertices, faces, materials=pra.Material(0.2), fs=16000)
    engine = room.room_engine

    # Segment entirely inside the room (stops before the x=4 wall): must NOT hit.
    _, wall_idx, _ = engine.next_wall_hit([1.0, 2.0, 2.0], [3.0, 2.0, 2.0], False)
    assert wall_idx == -1

    # Segment crossing x=4 wall: must hit at [4, 2, 2], distance 3.0.
    hit_pt, wall_idx, hit_dist = engine.next_wall_hit(
        [1.0, 2.0, 2.0], [5.0, 2.0, 2.0], False
    )
    assert wall_idx >= 0
    assert np.allclose(hit_pt, [4.0, 2.0, 2.0], atol=1e-4)
    assert np.isclose(hit_dist, 3.0, atol=1e-4)

    # Degenerate zero-length segment: must return no hit without NaN.
    hit_pt, wall_idx, _ = engine.next_wall_hit([2.0, 2.0, 2.0], [2.0, 2.0, 2.0], False)
    assert wall_idx == -1
    assert np.all(np.isfinite(hit_pt))


def test_from_mesh_matches_shoebox_ism():
    """Room.from_mesh on a box mesh must match ShoeBox ISM impulse response."""
    lx, ly, lz = 3.0, 4.0, 5.0
    src_loc = [1.001, 0.999, 1.002]
    mic_loc = [2.0, 3.0, 4.0]
    mat = pra.Material(energy_absorption=0.15)

    room_ref = pra.ShoeBox([lx, ly, lz], fs=16000, max_order=3, materials=mat)
    room_ref.add_source(src_loc).add_microphone(mic_loc)
    room_ref.compute_rir()

    vertices, faces = _make_box_mesh(lx, ly, lz)
    room_mesh = pra.Room.from_mesh(
        vertices=vertices,
        faces=faces,
        materials=mat,
        fs=16000,
        max_order=3,
    )
    room_mesh.add_source(src_loc).add_microphone(mic_loc)
    room_mesh.compute_rir()

    assert np.allclose(room_ref.rir[0][0], room_mesh.rir[0][0], rtol=1e-4, atol=1e-4)


def test_from_mesh_materials_and_validation():
    """Room.from_mesh supports per-face/multiband materials, names, and validates inputs."""
    vertices, faces = _make_box_mesh(3.0, 3.0, 3.0)
    n_faces = faces.shape[0]

    # Multiband single material + custom wall names
    mat_mb = pra.Material("hard_surface")
    names = [f"tri_{i}" for i in range(n_faces)]
    room = pra.Room.from_mesh(
        vertices=vertices,
        faces=faces,
        materials=mat_mb,
        wall_names=names,
        fs=16000,
        max_order=1,
        ray_tracing=True,
    )
    assert len(room.walls) == n_faces
    assert room.walls[0].name == "tri_0"
    assert room.is_multi_band

    # Per-face material list
    per_face_mats = [pra.Material(0.1 + 0.01 * i, 0.05) for i in range(n_faces)]
    room2 = pra.Room.from_mesh(vertices=vertices, faces=faces, materials=per_face_mats)
    assert np.isclose(room2.walls[3].absorption[0], 0.13)

    # Validation checks
    with pytest.raises(ValueError):
        pra.Room.from_mesh(vertices[:, :2], faces)  # wrong vertex dim
    with pytest.raises(ValueError):
        pra.Room.from_mesh(vertices, faces.astype(float))  # non-integer faces
    with pytest.raises(ValueError):
        bad_faces = faces.copy()
        bad_faces[0, 0] = 999
        pra.Room.from_mesh(vertices, bad_faces)  # out-of-range vertex index
    with pytest.raises(ValueError):
        overflow_faces = faces.astype(np.int64)
        overflow_faces[0, 0] = 1 << 32  # would wrap to 0 if cast to int32 first
        pra.Room.from_mesh(vertices, overflow_faces)
    with pytest.raises(ValueError):
        pra.Room.from_mesh(
            vertices, faces, materials=[pra.Material(0.1)] * 2
        )  # wrong count
    with pytest.raises(ValueError):
        pra.Room.from_mesh(vertices, faces, wall_names=["a", "b"])  # wrong count
    with pytest.raises(TypeError):
        pra.Room.from_mesh(vertices, faces, materials=[0.1] * n_faces)  # wrong type


def test_from_mesh_minimal_tetrahedron():
    """Verify BVH4_CPU handles the minimum 4-face 3D room (tetrahedron)."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
        ],
        dtype=np.int32,
    )
    room = pra.Room.from_mesh(
        vertices=vertices,
        faces=faces,
        materials=pra.Material(0.2, 0.1),
        fs=16000,
        max_order=1,
        ray_tracing=True,
    )
    room.add_source([0.5, 0.5, 0.5])
    room.add_microphone([1.0, 1.0, 1.0])
    room.set_ray_tracing(n_rays=500, receiver_radius=0.3, time_thres=0.5)
    room.compute_rir()

    assert len(room.rir[0][0]) > 0
    assert np.all(np.isfinite(room.rir[0][0]))
    assert len(room.room_engine.obstructing_walls) == 0
    assert room.room_engine.contains([0.5, 0.5, 0.5])
    assert not room.room_engine.contains([3.0, 3.0, 3.0])


def test_multithreaded_ray_tracing_equivalence_and_determinism():
    """Multi-threaded ray tracing must match single-threaded specular results and be deterministic."""
    # 1. Specular-only (no scattering): 1 thread vs 4 threads must match bit-for-bit.
    room = _make_u_room_3d(
        height=3.0, absorption=0.25, scattering=0.0, max_order=1, ray_tracing=True
    )
    room.add_source([1.0, 4.0, 1.5])
    room.add_microphone_array(np.array([[4.0, 2.5], [4.0, 1.0], [1.5, 1.5]]))
    room.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=1.0)

    old_threads = pra.constants.get("num_threads")
    try:
        pra.constants.set("num_threads", 1)
        room.ray_tracing()
        hist_1t = [h[0][0].copy() for h in room.rt_histograms]

        pra.constants.set("num_threads", 4)
        room.ray_tracing()
        hist_4t = [h[0][0].copy() for h in room.rt_histograms]

        for h1, h4 in zip(hist_1t, hist_4t):
            assert np.array_equal(h1, h4)

        # 2. Directional mic specular equivalence (exercises directional bins).
        room_dir = _make_u_room_3d(
            height=3.0, absorption=0.25, scattering=0.0, max_order=1, ray_tracing=True
        )
        dir_obj = pra.directivities.Cardioid(
            orientation=pra.directivities.DirectionVector(
                azimuth=0, colatitude=90, degrees=True
            ),
        )
        room_dir.add_source([1.0, 4.0, 1.5])
        room_dir.add_microphone([2.5, 1.0, 1.5], directivity=dir_obj)
        room_dir.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=1.0)

        pra.constants.set("num_threads", 1)
        room_dir.ray_tracing()
        dir_1t = [h.copy() for h in room_dir.rt_histograms[0][0]]

        pra.constants.set("num_threads", 4)
        room_dir.ray_tracing()
        dir_4t = [h.copy() for h in room_dir.rt_histograms[0][0]]

        for h1, h4 in zip(dir_1t, dir_4t):
            assert np.array_equal(h1, h4)

        # 3. With scattering + directional mic: bit-for-bit deterministic for
        # fixed seed both across repeated runs and across different thread counts.
        room_scat = _make_u_room_3d(
            height=3.0, absorption=0.25, scattering=0.25, max_order=1, ray_tracing=True
        )
        room_scat.add_source([1.0, 4.0, 1.5])
        room_scat.add_microphone([2.5, 1.0, 1.5], directivity=dir_obj)
        room_scat.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=1.0)

        pra.constants.set("num_threads", 1)
        pra.random.seed(123)
        room_scat.ray_tracing()
        h_1t = [h.copy() for h in room_scat.rt_histograms[0][0]]

        pra.constants.set("num_threads", 4)
        pra.random.seed(123)
        room_scat.ray_tracing()
        h_4t_run1 = [h.copy() for h in room_scat.rt_histograms[0][0]]

        pra.random.seed(123)
        room_scat.ray_tracing()
        h_4t_run2 = [h.copy() for h in room_scat.rt_histograms[0][0]]

        for a, b, c in zip(h_1t, h_4t_run1, h_4t_run2):
            assert np.array_equal(a, b)
            assert np.array_equal(b, c)

        # 4. Multi-source legacy Room with multiband materials & scattering:
        # bit-for-bit identical across thread counts (single base seed per source).
        mb_mat = pra.Material(
            energy_absorption={
                "coeffs": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
                "center_freqs": [125, 250, 500, 1000, 2000, 4000],
            },
            scattering=0.25,
        )
        room_ms = pra.ShoeBox(
            [7.0, 5.5, 3.0],
            fs=16000,
            materials=mb_mat,
            max_order=1,
            ray_tracing=True,
        )
        room_ms.add_source([1.5, 1.5, 1.5])
        room_ms.add_source([5.0, 4.0, 1.8])
        room_ms.add_microphone([3.5, 2.5, 1.4])
        room_ms.set_ray_tracing(n_rays=1500, receiver_radius=0.5, time_thres=0.8)

        pra.constants.set("num_threads", 1)
        pra.random.seed(777)
        room_ms.ray_tracing()
        ms_1t = [room_ms.rt_histograms[0][s][0].copy() for s in range(2)]

        pra.constants.set("num_threads", 4)
        pra.random.seed(777)
        room_ms.ray_tracing()
        ms_4t = [room_ms.rt_histograms[0][s][0].copy() for s in range(2)]

        for a, b in zip(ms_1t, ms_4t):
            assert np.array_equal(a, b)

        # 5. Legacy Room.ray_tracing rejects mismatched energy band count.
        unit_vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        bad_energies = np.ones((2, 1), dtype=np.float32)
        with pytest.raises(RuntimeError, match="energy bands"):
            room_ms.room_engine.ray_tracing(
                unit_vecs, bad_energies, np.array([1.5, 1.5, 1.5], dtype=np.float32), 2
            )
    finally:
        pra.constants.set("num_threads", old_threads)
