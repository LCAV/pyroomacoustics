import numpy as np
import pytest
from scipy.signal import fftconvolve

import pyroomacoustics as pra

fs = 16000
n_mics = 4
mics = pra.linear_2D_array([2.0, 1.5], n_mics, 0.0, 0.04)


@pytest.mark.parametrize("zpf, zpb", [(0, 0), (0, 128), (64, 128), (64, 0)])
def test_process_frequency_domain(zpf, zpb):
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(n_mics, 4000))
    # the filters fit in the zero padding so that there is no aliasing
    filters = rng.normal(size=(n_mics, zpb + 1))

    bf = pra.Beamformer(mics, fs, N=512, zpf=zpf, zpb=zpb)
    bf.weights = np.fft.rfft(filters, n=bf.N, axis=1).conj()
    bf.record(signals, fs)
    output = bf.process(FD=True)

    expected = sum(fftconvolve(f, s) for f, s in zip(filters, signals))
    delay = bf.L - bf.hop
    n_samples = min(len(output), signals.shape[1]) - delay

    # at most one frame, and the front padding, is missing at the end
    assert n_samples >= signals.shape[1] - bf.L - zpf
    np.testing.assert_allclose(
        output[delay : delay + n_samples], expected[:n_samples], atol=1e-10
    )


def test_add_keeps_parameters():
    bf1 = pra.Beamformer(mics, fs, N=512, Lg=128, hop=100, zpf=64, zpb=32)
    bf2 = pra.Beamformer(mics + 1.0, fs, N=512, Lg=128)

    bf = bf1 + bf2

    np.testing.assert_array_equal(bf.R, np.concatenate((bf1.R, bf2.R), axis=1))
    for name in ["fs", "N", "Lg", "hop", "zpf", "zpb", "L"]:
        assert getattr(bf, name) == getattr(bf1, name), name
