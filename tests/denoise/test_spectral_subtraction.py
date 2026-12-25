import numpy as np

import pyroomacoustics as pra


def test_spectral_subtraction_digital_silence():
    x = 0.1 * np.random.default_rng(0).standard_normal(16000)
    x[:2000] = 0.0

    y = pra.denoise.apply_spectral_sub(x, nfft=512)

    assert np.all(np.isfinite(y))
    # frames made only of zeros stay silent
    np.testing.assert_array_equal(y[:1792], 0.0)
