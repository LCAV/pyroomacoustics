import numpy as np
import pytest

import pyroomacoustics as pra


def test_soundsource_basic():
    the_signal = np.ones(10)
    source = pra.SoundSource([1.0, 1.0], signal=the_signal)

    the_signal_2 = np.zeros(10)
    source.add_signal(the_signal_2)


def _source_with_images(material):
    room = pra.ShoeBox([6, 5, 4], fs=16000, max_order=3, materials=material)
    room.add_source([1.0, 1.0, 1.0])
    room.add_microphone([3.0, 3.0, 2.0])
    room.image_source_model()
    return room.sources[0], room.mic_array.R[:, 0]


def _strength(source, ref_point):
    return np.linalg.norm(source.damping, axis=0) / source.distance(ref_point)


@pytest.mark.parametrize("material", [pra.Material(0.3), pra.Material("hard_surface")])
def test_strongest_ordering(material):
    source, mic = _source_with_images(material)
    strength = _strength(source, mic)

    source.set_ordering("strongest", ref_point=mic)

    n = strength.shape[0]
    np.testing.assert_allclose(_strength(source[:n], mic), np.sort(strength)[::-1])
    np.testing.assert_allclose(_strength(source[:5], mic), np.sort(strength)[::-1][:5])


def test_strongest_differs_from_nearest():
    # the image at distance 2 is heavily damped, the one at distance 3 is not
    source = pra.SoundSource(
        [1.0, 0.0],
        images=np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]),
        damping=np.array([[1.0, 0.1, 0.9]]),
        orders=np.array([0, 1, 1]),
        walls=np.array([-1, 0, 1]),
        generators=np.array([-1, 0, 0]),
    )
    mic = np.zeros(2)

    source.set_ordering("strongest", ref_point=mic)
    np.testing.assert_allclose(source[:3].images[0], [1.0, 3.0, 2.0])

    source.set_ordering("nearest", ref_point=mic)
    np.testing.assert_allclose(source[:3].images[0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("ordering", ["nearest", "strongest"])
def test_integer_index(ordering):
    source, mic = _source_with_images(pra.Material(0.3))
    source.set_ordering(ordering, ref_point=mic)

    first = source[0]

    # the direct path is both the nearest and the strongest
    assert first.images.shape == (3, 1)
    np.testing.assert_allclose(first.images[:, 0], source.position)


if __name__ == "__main__":
    test_soundsource_basic()
