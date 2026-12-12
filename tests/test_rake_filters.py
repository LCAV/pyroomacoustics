import numpy as np
import pytest

import pyroomacoustics as pra

room = pra.ShoeBox([4, 6], fs=16000, max_order=1)

# add sources in the room
room.add_source([2, 1.5])  # nice source
room.add_source([2, 4.5])  # interferer

# add a circular beamforming array
shape = pra.circular_2D_array([2.5, 3], 8, 0.0, 0.15)
bf = pra.Beamformer(shape, room.fs, Lg=128)
room.add_microphone_array(bf)

# run the ISM
room.image_source_model()

# the noise matrix, note that the size is the number of
# sensors multiplied by the filter size
Rn = np.eye(bf.M * bf.Lg) * 1e-5


@pytest.mark.parametrize("attn", [False, True])
def test_far_field_steering(attn):
    array = pra.Beamformer(np.array([[2.0, 2.3, 2.1], [3.0, 3.1, 3.4]]), 16000)
    directions = np.array([[0.6, -0.8], [0.8, 0.6]])
    ranges = np.array([8.0, 13.0])
    sources = array.center + directions * ranges
    frequency = 750
    steering = array.steering_vector_2D_from_point
    result = steering(frequency, sources, ff=True, attn=attn)
    for i in range(sources.shape[1]):
        projection = array.R.T @ directions[:, i]
        delay = (projection.max() - projection) / pra.constants.get("c")
        expected = np.exp(-2j * np.pi * frequency * delay)
        if attn:
            expected /= 4 * np.pi * ranges[i]
        np.testing.assert_allclose(result[:, i], expected)
        single = steering(frequency, sources[:, i], ff=True, attn=attn)
        np.testing.assert_allclose(result[:, i], single[:, 0])


def test_far_field_source_at_center():
    with pytest.raises(ValueError, match="array center"):
        bf.steering_vector_2D_from_point(750, bf.center, ff=True)


def test_rake_max_udr_filters():
    # no interferer
    bf.rake_max_udr_filters(
        room.sources[0][:4], R_n=Rn.copy(), delay=0.004, epsilon=1e-2
    )
    # with interferer
    bf.rake_max_udr_filters(
        room.sources[0][:4],
        interferer=room.sources[1][:4],
        R_n=Rn.copy(),
        delay=0.004,
        epsilon=1e-2,
    )


def test_perceptual_filters():
    # no interferer
    bf.rake_perceptual_filters(
        room.sources[0][:4], R_n=Rn.copy(), delay=0.004, d_relax=0.004
    )
    # with interferer
    bf.rake_perceptual_filters(
        room.sources[0][:4],
        interferer=room.sources[1][:4],
        R_n=Rn.copy(),
        delay=0.004,
        d_relax=0.004,
    )


def test_max_sinr_filters():
    sinr = bf.rake_max_sinr_filters(
        room.sources[0][:4], room.sources[1][:4], Rn.copy(), epsilon=1e-2
    )
    assert bf.filters.shape == (bf.M, bf.Lg)
    assert np.isfinite(sinr) and sinr > 0


def test_distortionless_filters():
    bf.rake_distortionless_filters(
        room.sources[0][:4],
        room.sources[1][:4],
        Rn.copy(),
        delay=0.004,
        epsilon=1e-2,
    )
    H = pra.soundsource.build_rir_matrix(
        bf.R,
        (room.sources[0][:4], room.sources[1][:4]),
        bf.Lg,
        bf.fs,
        epsilon=1e-2,
        unit_damping=True,
    )
    L = H.shape[1] // 2
    response = bf.filters.reshape(-1) @ H[:, :L]
    expected = np.zeros(L)
    expected[int(0.004 * bf.fs)] = 1.0
    np.testing.assert_allclose(response, expected, atol=1e-6)


def test_one_forcing_filters():
    array = pra.Beamformer(pra.circular_2D_array([2.5, 3], 4, 0.0, 0.15), 16000, Lg=400)
    room.mic_array = array
    room.image_source_model()
    try:
        sinr = array.rake_one_forcing_filters(
            room.sources[0], room.sources[1], np.eye(4 * 400) * 1e-5, epsilon=1e-2
        )
    finally:
        room.mic_array = bf
        room.image_source_model()
    assert array.filters.shape == (4, 400)
    assert np.isfinite(sinr).all()


def _check_max_udr(array, source, interferer, R_n):
    import scipy.linalg as la

    array.rake_max_udr_weights(source, interferer, R_n=R_n)

    for i, f in enumerate(array.frequencies[1:], start=1):
        A_good = array.steering_vector_2D_from_point(f, source.images)
        a_bad = array.steering_vector_2D_from_point(f, interferer.images).sum(
            axis=1, keepdims=True
        )
        R_nq = R_n + a_bad @ a_bad.conj().T
        w = array.weights[:, i]
        udr = np.real(w.conj() @ A_good @ A_good.conj().T @ w) / np.real(
            w.conj() @ R_nq @ w
        )
        udr_max = la.eigh(A_good @ A_good.conj().T, R_nq, eigvals_only=True)[-1]
        np.testing.assert_allclose(udr, udr_max, rtol=1e-6)


@pytest.mark.parametrize("direct_only", [True, False])
def test_rake_max_udr_weights(direct_only):
    # the direct path only, or the direct path and all first order images
    source = room.sources[0][0:1] if direct_only else room.sources[0]
    _check_max_udr(bf, source, room.sources[1], np.eye(bf.M) * 1e-3)


def test_rake_max_udr_weights_more_images_than_mics():
    room2 = pra.ShoeBox([5, 7], fs=16000, max_order=2)
    room2.add_source([2, 1.5])
    room2.add_source([3.1, 5.2])
    array = pra.Beamformer(pra.circular_2D_array([2.5, 3], 4, 0.1, 0.1), 16000, N=128)
    room2.add_microphone_array(array)
    room2.image_source_model()
    _check_max_udr(array, room2.sources[0], room2.sources[1], np.eye(4) * 1e-4)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    bf.rake_perceptual_filters(
        room.sources[0][:4], interferer=room.sources[1][:4], R_n=Rn, epsilon=0.1
    )
    bf.plot()

    room.plot(img_order=1, freq=[700.0, 1000.0, 2000.0])

    plt.show()
