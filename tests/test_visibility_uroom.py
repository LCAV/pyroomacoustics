"""Exact 3D ISM image-source coordinates and per-mic visibility in a non-convex U-room."""

import numpy as np

import pyroomacoustics as pra


def _run_uroom_3d():
    fs = 8000
    absorption = 0.90
    e_abs = 1.0 - (1.0 - absorption) ** 2

    corners = np.array(
        [
            [0, 5, 5, 3, 3, 2, 2, 0],
            [0, 0, 5, 5, 2, 2, 5, 5],
        ],
        dtype=float,
    )
    room = pra.Room.from_corners(
        corners,
        materials=pra.Material(e_abs),
        fs=fs,
        max_order=2,
    )
    room.extrude(5.0, materials=pra.Material(e_abs))

    room.add_source([1.0, 4.0, 2.0])

    # 3 microphones (all paths kept well clear of the reflex corner at (2, 2)):
    # 0: opposite arm (4, 4, 2.5) — only south-wall reflections can clear the central notch
    # 1: middle corridor (2.0, 0.8, 2.5) — clear sightline into west arm + floor/ceiling combos
    # 2: outside in the central notch (2.5, 4, 2.5) — sees nothing
    mics = pra.MicrophoneArray(
        np.array(
            [
                [4.0, 2.0, 2.5],
                [4.0, 0.8, 4.0],
                [2.5, 2.5, 2.5],
            ]
        ),
        fs,
    )
    room.add_microphone_array(mics)
    room.image_source_model()
    return room


def _visible_images_sorted(room, mic_idx):
    vis = room.visibility[0][mic_idx].astype(bool)
    imgs = room.sources[0].images[:, vis]
    if imgs.shape[1] == 0:
        return imgs
    order = np.lexsort(imgs)
    return imgs[:, order]


# Exact expected 3D image coordinates visible from mic 0 (opposite east arm):
# 1st-order south reflection (1, -4, 2), 2nd-order floor+south (1, -4, -2),
# and 2nd-order south+ceiling (1, -4, 8).
EXPECTED_OPPOSITE_SIDE = np.array(
    [
        [1.0, 1.0, 1.0],
        [-4.0, -4.0, -4.0],
        [-2.0, 2.0, 8.0],
    ]
)

# Exact expected 3D image coordinates visible from mic 1 (middle corridor):
# symmetric across z = {-8, -2, 2, 8, 12} with no near-corner grazing rays.
EXPECTED_MIDDLE = np.array(
    [
        [
            1.0,
            1.0,
            -1.0,
            1.0,
            1.0,
            1.0,
            -1.0,
            1.0,
            -3.0,
            -1.0,
            1.0,
            -1.0,
            1.0,
            1.0,
            1.0,
            -1.0,
            1.0,
            1.0,
            1.0,
        ],
        [
            4.0,
            -4.0,
            4.0,
            4.0,
            6.0,
            -6.0,
            -4.0,
            -4.0,
            4.0,
            4.0,
            4.0,
            6.0,
            6.0,
            14.0,
            -4.0,
            4.0,
            4.0,
            6.0,
            4.0,
        ],
        [
            -8.0,
            -2.0,
            -2.0,
            -2.0,
            -2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            8.0,
            8.0,
            8.0,
            8.0,
            12.0,
        ],
    ]
)


def test_uroom_3d_visibility_opposite_side():
    room = _run_uroom_3d()
    imgs = _visible_images_sorted(room, 0)
    assert imgs.shape == EXPECTED_OPPOSITE_SIDE.shape
    np.testing.assert_allclose(imgs, EXPECTED_OPPOSITE_SIDE, atol=1e-5)


def test_uroom_3d_visibility_middle():
    room = _run_uroom_3d()
    imgs = _visible_images_sorted(room, 1)
    assert imgs.shape == EXPECTED_MIDDLE.shape
    np.testing.assert_allclose(imgs, EXPECTED_MIDDLE, atol=1e-5)


def test_uroom_3d_visibility_outside():
    room = _run_uroom_3d()
    imgs = _visible_images_sorted(room, 2)
    assert imgs.shape == (3, 0)
    assert not np.any(room.visibility[0][2])


def test_uroom_3d_matches_stateless_api():
    room = _run_uroom_3d()
    sim = room.to_simulator()
    res = sim.compute_rir(
        [1.0, 4.0, 2.0],
        [[4.0, 4.0, 2.5], [2.0, 0.8, 2.5]],
        return_paths=True,
    )
    for mic_idx, expected in enumerate([EXPECTED_OPPOSITE_SIDE, EXPECTED_MIDDLE]):
        vis = res.ism_paths[0].visible_mics[mic_idx].astype(bool)
        imgs = res.ism_paths[0].images[vis].T
        imgs = imgs[:, np.lexsort(imgs)]
        assert imgs.shape == expected.shape
        np.testing.assert_allclose(imgs, expected, atol=1e-5)
