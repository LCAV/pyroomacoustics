"""
2022, Robin Scheibler

This test just checks that the ray tracing runs properly without segfault
for the Shoebox rooms.

It was created to address Issue #293 on github.
https://github.com/LCAV/pyroomacoustics/issues/293<Paste>
"""

import numpy as np

import pyroomacoustics as pra


def test_issue293_segfault_2d():
    np.random.seed(0)
    for i in range(10):
        room_dim = [30.0, 30.0]
        source = [2.0, 3.0]
        mic_array = [[8.0], [8.0]]

        room = pra.ShoeBox(
            room_dim,
            ray_tracing=True,
            materials=pra.Material(energy_absorption=0.1, scattering=0.1),
            air_absorption=False,
            max_order=1,
        )

        room.add_microphone_array(mic_array)
        room.add_source(source)
        room.set_ray_tracing(n_rays=10_000)
        room.compute_rir()


def test_issue293_segfault_3d():
    np.random.seed(0)
    for i in range(10):
        room_dim = [5, 5, 5]
        source = [2, 3, 3]
        mic_array = [[4.5], [4.5], [4.5]]

        room = pra.ShoeBox(
            room_dim,
            ray_tracing=True,
            materials=pra.Material(energy_absorption=0.1, scattering=0.1),
            air_absorption=False,
            max_order=0,
        )
        room.add_microphone_array(mic_array)
        room.add_source(source)
        room.set_ray_tracing(n_rays=10_000)
        room.compute_rir()


def test_shoebox_rt_slab_asymmetric_materials_and_corner_ray():
    """ShoeBox slab RT matches general Room with asymmetric per-wall materials and stops escaping corner rays."""
    lx, ly, lz = 4.0, 5.0, 3.0

    # Distinct absorption per wall so any wall-index mis-mapping fails loudly
    mats_3d = {
        "west": pra.Material(0.10, 0.0),
        "east": pra.Material(0.35, 0.0),
        "south": pra.Material(0.20, 0.0),
        "north": pra.Material(0.45, 0.0),
        "floor": pra.Material(0.15, 0.0),
        "ceiling": pra.Material(0.50, 0.0),
    }
    sb3 = pra.ShoeBox(
        [lx, ly, lz], fs=16000, max_order=1, materials=mats_3d, ray_tracing=True
    )
    sb3.add_source([1.1, 1.7, 1.3]).add_microphone([3.0, 3.5, 1.8])
    sb3.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    sb3.ray_tracing()

    corners2 = np.array([[0, lx, lx, 0], [0, 0, ly, ly]], dtype=float)
    # from_corners edge order: south (0->1), east (1->2), north (2->3), west (3->0)
    mats_2d_list = [
        mats_3d["south"],
        mats_3d["east"],
        mats_3d["north"],
        mats_3d["west"],
    ]
    gen3 = pra.Room.from_corners(
        corners2, fs=16000, materials=mats_2d_list, max_order=1, ray_tracing=True
    )
    gen3.extrude(
        lz, materials={"floor": mats_3d["floor"], "ceiling": mats_3d["ceiling"]}
    )
    gen3.add_source([1.1, 1.7, 1.3]).add_microphone([3.0, 3.5, 1.8])
    gen3.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    gen3.ray_tracing()

    h_sb = sb3.rt_histograms[0][0][0]
    h_gen = gen3.rt_histograms[0][0][0]
    n_min = min(h_sb.shape[-1], h_gen.shape[-1])
    assert np.allclose(h_sb[:, :n_min], h_gen[:, :n_min], rtol=1e-2, atol=1e-2)

    # 2D comparison with asymmetric per-wall materials
    mats_2d = {k: mats_3d[k] for k in ("west", "east", "south", "north")}
    sb2 = pra.ShoeBox(
        [lx, ly], fs=16000, max_order=1, materials=mats_2d, ray_tracing=True
    )
    sb2.add_source([1.1, 1.7]).add_microphone([3.0, 3.5])
    sb2.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    sb2.ray_tracing()

    gen2 = pra.Room.from_corners(
        corners2, fs=16000, materials=mats_2d_list, max_order=1, ray_tracing=True
    )
    gen2.add_source([1.1, 1.7]).add_microphone([3.0, 3.5])
    gen2.set_ray_tracing(n_rays=2000, receiver_radius=0.5, time_thres=0.5)
    gen2.ray_tracing()

    h2_sb = sb2.rt_histograms[0][0][0]
    h2_gen = gen2.rt_histograms[0][0][0]
    n2_min = min(h2_sb.shape[-1], h2_gen.shape[-1])
    assert np.allclose(h2_sb[:, :n2_min], h2_gen[:, :n2_min], rtol=1e-2, atol=1e-2)

    # Degenerate corner-grazing ray starting within libroom_eps of north wall
    # pointing outward along +y must terminate (-1), NOT escape outside the box.
    hit_pt, wall_idx, _ = sb2.room_engine.next_wall_hit(
        [lx, ly - 5e-6], [lx - 0.6, ly - 5e-6 + 0.8], False
    )
    assert wall_idx == -1

    # Scattering ray tracing on ShoeBox (exercises RayScratch + is_shoebox fast path)
    sb_scat = pra.ShoeBox(
        [lx, ly, lz],
        fs=16000,
        max_order=1,
        materials=pra.Material("hard_surface", scattering=0.2),
        ray_tracing=True,
    )
    sb_scat.add_source([1.1, 1.7, 1.3]).add_microphone([3.0, 3.5, 1.8])
    sb_scat.set_ray_tracing(n_rays=1000, receiver_radius=0.5, time_thres=0.5)
    sb_scat.compute_rir()
    assert np.all(np.isfinite(sb_scat.rir[0][0]))
    assert np.max(np.abs(sb_scat.rir[0][0])) > 0


def test_image_source_shoebox_parity_2d_and_3d():
    """Rewritten zero-alloc image_source_shoebox matches general Room in 2D and 3D."""
    lx, ly, lz = 4.0, 5.0, 3.0
    mics_3d = np.array([[2.5, 1.1], [3.2, 1.7], [1.8, 1.3]])  # 2nd mic == source!
    src_3d = [1.1, 1.7, 1.3]
    mats = pra.Material("hard_surface")

    for max_order in (0, 3):
        sb = pra.ShoeBox([lx, ly, lz], fs=16000, max_order=max_order, materials=mats)
        sb.add_source(src_3d).add_microphone_array(mics_3d)
        sb.image_source_model()

        corners2 = np.array([[0, lx, lx, 0], [0, 0, ly, ly]], dtype=float)
        gen = pra.Room.from_corners(
            corners2, fs=16000, materials=mats, max_order=max_order
        )
        gen.extrude(lz, materials=mats)
        gen.add_source(src_3d).add_microphone_array(mics_3d)
        gen.image_source_model()

        # General DFS ISM can generate multiple reflection paths to the same
        # image location, with visibility selecting the unique visible one per mic.
        vis0 = gen.visibility[0][0].astype(bool)
        gen_imgs = gen.sources[0].images[:, vis0]
        gen_damp = gen.sources[0].damping[:, vis0]
        gen_ords = gen.sources[0].orders[vis0]
        gen_dirs0 = gen.sources[0].directions[0, :, vis0].T  # (3, N)

        assert sb.sources[0].images.shape == gen_imgs.shape
        assert np.all(np.isfinite(sb.sources[0].directions))

        # Sort images lexicographically to compare order-independently
        def _sort_key(imgs):
            return np.lexsort((imgs[2], imgs[1], imgs[0]))

        ks = _sort_key(sb.sources[0].images)
        kg = _sort_key(gen_imgs)
        assert np.allclose(sb.sources[0].images[:, ks], gen_imgs[:, kg], atol=1e-4)
        assert np.allclose(sb.sources[0].damping[:, ks], gen_damp[:, kg], atol=1e-4)
        assert np.array_equal(sb.sources[0].orders[ks], gen_ords[kg])
        assert np.allclose(
            sb.sources[0].directions[0, :, ks].T, gen_dirs0[:, kg], atol=1e-4
        )

    # 2D ShoeBox ISM parity
    sb2 = pra.ShoeBox([lx, ly], fs=16000, max_order=3, materials=pra.Material(0.2))
    sb2.add_source([1.1, 1.7]).add_microphone([2.5, 3.2])
    sb2.compute_rir()

    gen2 = pra.Room.from_corners(
        np.array([[0, lx, lx, 0], [0, 0, ly, ly]], dtype=float),
        fs=16000,
        materials=pra.Material(0.2),
        max_order=3,
    )
    gen2.add_source([1.1, 1.7]).add_microphone([2.5, 3.2])
    gen2.compute_rir()

    n_min = min(len(sb2.rir[0][0]), len(gen2.rir[0][0]))
    assert np.allclose(sb2.rir[0][0][:n_min], gen2.rir[0][0][:n_min], atol=1e-4)


def test_intersect_ray_shoebox_2d_and_3d():
    """Direct unit tests for Room::intersect_ray_shoebox via next_wall_hit in 2D and 3D."""
    lx, ly, lz = 4.0, 5.0, 3.0

    # --- 3D ShoeBox: wall order is 0=west, 1=east, 2=south, 3=north, 4=floor, 5=ceiling ---
    sb3 = pra.ShoeBox([lx, ly, lz], fs=16000, materials=pra.Material(0.2))
    eng3 = sb3.room_engine
    p3 = np.array([1.2, 2.3, 1.4])

    expected_3d = [
        (np.array([-1.0, 0.0, 0.0]), 0, np.array([0.0, 2.3, 1.4]), 1.2),
        (np.array([1.0, 0.0, 0.0]), 1, np.array([lx, 2.3, 1.4]), lx - 1.2),
        (np.array([0.0, -1.0, 0.0]), 2, np.array([1.2, 0.0, 1.4]), 2.3),
        (np.array([0.0, 1.0, 0.0]), 3, np.array([1.2, ly, 1.4]), ly - 2.3),
        (np.array([0.0, 0.0, -1.0]), 4, np.array([1.2, 2.3, 0.0]), 1.4),
        (np.array([0.0, 0.0, 1.0]), 5, np.array([1.2, 2.3, lz]), lz - 1.4),
    ]
    for d, exp_wall, exp_pos, exp_dist in expected_3d:
        hit_pos, wall_idx, hit_dist = eng3.next_wall_hit(p3, p3 + 10.0 * d, False)
        assert wall_idx == exp_wall
        assert np.allclose(hit_pos, exp_pos, atol=1e-5)
        assert np.isclose(hit_dist, exp_dist, atol=1e-5)

    # Diagonal 3D ray: hits ceiling (t = (3 - 1.4) / 0.8 = 2.0) before east/north
    diag3 = np.array([0.6, 0.0, 0.8])
    hit_pos, wall_idx, hit_dist = eng3.next_wall_hit(p3, p3 + 10.0 * diag3, False)
    assert wall_idx == 5
    assert np.allclose(hit_pos, p3 + 2.0 * diag3, atol=1e-5)
    assert np.isclose(hit_dist, 2.0, atol=1e-5)

    # Ray starting ON west wall (x=0): pointing inward hits east; pointing outward terminates
    on_west = np.array([0.0, 2.0, 1.5])
    hit_pos, wall_idx, hit_dist = eng3.next_wall_hit(
        on_west, on_west + np.array([10.0, 0.0, 0.0]), False
    )
    assert wall_idx == 1
    assert np.allclose(hit_pos, [lx, 2.0, 1.5], atol=1e-5)
    assert np.isclose(hit_dist, lx, atol=1e-5)

    hit_pos, wall_idx, _ = eng3.next_wall_hit(
        on_west, on_west + np.array([-10.0, 0.0, 0.0]), False
    )
    assert wall_idx == -1
    assert np.all(np.isfinite(hit_pos))

    # 3D corner-grazing ray whose transverse coordinate escapes outside the box
    hit_pos, wall_idx, _ = eng3.next_wall_hit(
        [lx, ly - 5e-6, 1.5], [lx - 0.6, ly - 5e-6 + 0.8, 1.5], False
    )
    assert wall_idx == -1
    assert np.all(np.isfinite(hit_pos))

    # Degenerate zero-length segment and scattered_ray=True on ShoeBox
    hit_pos, wall_idx, _ = eng3.next_wall_hit(p3, p3, False)
    assert wall_idx == -1
    assert np.all(np.isfinite(hit_pos))

    hit_pos, wall_idx, hit_dist = eng3.next_wall_hit(p3, [3.0, 4.0, 2.0], True)
    assert wall_idx == -1
    assert hit_dist == 0.0
    assert np.all(np.isfinite(hit_pos))

    # --- 2D ShoeBox: wall order is 0=south(y=0), 1=east(x=Lx), 2=north(y=Ly), 3=west(x=0) ---
    sb2 = pra.ShoeBox([lx, ly], fs=16000, materials=pra.Material(0.2))
    eng2 = sb2.room_engine
    p2 = np.array([1.2, 2.3])

    expected_2d = [
        (np.array([0.0, -1.0]), 0, np.array([1.2, 0.0]), 2.3),
        (np.array([1.0, 0.0]), 1, np.array([lx, 2.3]), lx - 1.2),
        (np.array([0.0, 1.0]), 2, np.array([1.2, ly]), ly - 2.3),
        (np.array([-1.0, 0.0]), 3, np.array([0.0, 2.3]), 1.2),
    ]
    for d, exp_wall, exp_pos, exp_dist in expected_2d:
        hit_pos, wall_idx, hit_dist = eng2.next_wall_hit(p2, p2 + 10.0 * d, False)
        assert wall_idx == exp_wall
        assert np.allclose(hit_pos, exp_pos, atol=1e-5)
        assert np.isclose(hit_dist, exp_dist, atol=1e-5)

    # Diagonal 2D ray: hits east (t = (4 - 1.2) / 0.8 = 3.5) before north (t = 2.7 / 0.6 = 4.5)
    diag2 = np.array([0.8, 0.6])
    hit_pos, wall_idx, hit_dist = eng2.next_wall_hit(p2, p2 + 10.0 * diag2, False)
    assert wall_idx == 1
    assert np.allclose(hit_pos, p2 + 3.5 * diag2, atol=1e-5)
    assert np.isclose(hit_dist, 3.5, atol=1e-5)

    # Ray starting ON south wall (y=0): inward hits north; outward terminates
    on_south = np.array([2.0, 0.0])
    hit_pos, wall_idx, hit_dist = eng2.next_wall_hit(
        on_south, on_south + np.array([0.0, 10.0]), False
    )
    assert wall_idx == 2
    assert np.allclose(hit_pos, [2.0, ly], atol=1e-5)
    assert np.isclose(hit_dist, ly, atol=1e-5)

    hit_pos, wall_idx, _ = eng2.next_wall_hit(
        on_south, on_south + np.array([0.0, -10.0]), False
    )
    assert wall_idx == -1
    assert np.all(np.isfinite(hit_pos))

    # Degenerate zero-length segment and scattered_ray=True in 2D
    hit_pos, wall_idx, _ = eng2.next_wall_hit(p2, p2, False)
    assert wall_idx == -1
    assert np.all(np.isfinite(hit_pos))

    hit_pos, wall_idx, hit_dist = eng2.next_wall_hit(p2, [3.0, 4.0], True)
    assert wall_idx == -1
    assert hit_dist == 0.0
    assert np.all(np.isfinite(hit_pos))


if __name__ == "__main__":
    test_issue293_segfault_2d()
    test_issue293_segfault_3d()
