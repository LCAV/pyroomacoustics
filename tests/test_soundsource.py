import numpy as np

import pyroomacoustics as pra


def test_soundsource_basic():
    the_signal = np.ones(10)
    source = pra.SoundSource([1.0, 1.0], signal=the_signal)

    the_signal_2 = np.zeros(10)
    source.add_signal(the_signal_2)


def test_soundsource_slice_by_order_after_ism():
    room = pra.ShoeBox([4, 6, 3], fs=16000, max_order=2)
    room.add_source([2.0, 1.5, 1.2])
    room.add_microphone([2.5, 3.0, 1.4])
    room.image_source_model()

    source = room.sources[0]
    assert source.max_order == 2

    # slices select image sources by reflection order
    for k in range(3):
        sub = source[: k + 1]
        n_expected = np.sum(source.orders <= k)
        assert sub.images.shape[1] == n_expected
        np.testing.assert_array_equal(sub.orders, source.orders[source.orders <= k])
    assert source[1].images.shape[1] == np.sum(source.orders == 1)

    # all image sources are kept by default
    assert source.get_damping().shape == source.damping.shape


if __name__ == "__main__":
    test_soundsource_basic()
