import numpy as np
import pytest

import pyroomacoustics as pra

_FS = 16000

mic_dir0 = pra.FigureEight(
    orientation=pra.DirectionVector(azimuth=90, colatitude=15, degrees=True)
)
mic_dir1 = pra.FigureEight(
    orientation=pra.DirectionVector(azimuth=180, colatitude=15, degrees=True)
)


@pytest.mark.parametrize("shape", ((1, 2, 3), (10, 2), (1, 10), (10,)))
def test_microphone_array_invalid_shape(shape):

    locs = np.ones(shape)
    with pytest.raises(ValueError):
        pra.MicrophoneArray(locs, fs=_FS)


@pytest.mark.parametrize(
    "directivity, exception_type",
    (
        ("omni", TypeError),
        (["omni"] * 3, TypeError),
        ([mic_dir0, "omni", mic_dir1] * 3, TypeError),
        ([mic_dir0, mic_dir1], ValueError),
    ),
)
def test_microphone_array_invalid_directivity(directivity, exception_type):

    locs = np.ones((3, 3))
    with pytest.raises(exception_type):
        pra.MicrophoneArray(locs, fs=_FS, directivity=directivity)


@pytest.mark.parametrize(
    "shape, with_dir, same_dir",
    (
        ((2, 1), False, False),
        ((2, 2), False, False),
        ((2, 3), False, False),
        ((3, 1), False, False),
        ((3, 3), False, False),
        ((3, 4), False, False),
        ((2, 3), True, False),
        ((3, 4), True, False),
        ((2, 3), True, True),
        ((3, 4), True, True),
    ),
)
def test_microphone_array_shape_correct(shape, with_dir, same_dir):

    locs = np.ones(shape)
    if with_dir:
        if same_dir:
            mdir = [mic_dir0] * shape[1]
        else:
            mdir = [mic_dir0, mic_dir1] + [None] * (shape[1] - 2)
    else:
        mdir = None
    mic_array = pra.MicrophoneArray(locs, fs=_FS, directivity=mdir)

    assert mic_array.dim == shape[0]
    assert mic_array.M == shape[1]
    assert mic_array.nmic == mic_array.M
    assert len(mic_array.directivity) == shape[1]


@pytest.mark.parametrize(
    "shape1, shape2, with_dir, from_raw_locs",
    (
        ((3, 2), (3, 2), False, False),
        ((3, 2), (3, 2), False, True),
        ((3, 2), (3, 2), False, False),
        ((3, 2), (3, 2), False, True),
        ((3, 2), (3, 2), True, False),
        ((3, 2), (3, 2), True, True),
        ((3, 2), (3, 1), False, False),
        ((3, 2), (3, 1), False, True),
    ),
)
def test_microphone_array_append(shape1, shape2, with_dir, from_raw_locs):
    if with_dir:
        mdir = [mic_dir0, mic_dir1] + [None] * (shape1[1] - 2)
    else:
        mdir = None

    mic_array = pra.MicrophoneArray(np.ones(shape1), fs=_FS, directivity=mdir)

    if from_raw_locs:
        mic_array.append(np.ones(shape2))

    else:
        mic_array.append(pra.MicrophoneArray(np.ones(shape2), fs=_FS))

    assert mic_array.nmic == shape1[1] + shape2[1]
    assert len(mic_array.directivity) == shape1[1] + shape2[1]


def test_microphone_array_append_with_existing_signals():
    mic_array = pra.MicrophoneArray(np.ones((3, 2)), fs=_FS)
    mic_array.signals = np.random.randn(2, 1000)
    new_mic_array = pra.MicrophoneArray(np.ones((3, 1)), fs=_FS)
    mic_array.append(new_mic_array)
    assert mic_array.nmic == 3


@pytest.mark.parametrize("phi0", (0, 30, 90.0, -45, 390))
@pytest.mark.parametrize("center", ([3.0, 2.0], [3.0, 2.0, 1.5]))
def test_circular_microphone_array_xyplane_phi0_degrees(phi0, center):
    n_mics, radius = 6, 0.1
    directivity = pra.Cardioid(orientation=pra.DirectionVector(azimuth=0))
    mic_array = pra.circular_microphone_array_xyplane(
        center, n_mics, phi0, radius, _FS, directivity=directivity
    )

    azimuth = np.radians(phi0 + 360 * np.arange(n_mics) / n_mics)
    outward = np.array([np.cos(azimuth), np.sin(azimuth), np.zeros(n_mics)])

    offsets = mic_array.R - np.array(center)[:, None]
    np.testing.assert_allclose(offsets, radius * outward[: len(center)], atol=1e-12)

    # the main lobe of every microphone faces away from the center
    for mic_dir, direction in zip(mic_array.directivity, outward.T):
        resp = mic_dir.get_response_cartesian(direction[None])
        np.testing.assert_allclose(resp, 1.0, atol=1e-6)
