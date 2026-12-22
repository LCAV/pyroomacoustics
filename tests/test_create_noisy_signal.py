from __future__ import division, print_function

import os
from unittest import TestCase

import numpy as np
from scipy.io import wavfile

from pyroomacoustics import create_noisy_signal, normalize, rms

tol = 1e-5

signal_fp = os.path.join(
    os.path.dirname(__file__),
    "..",
    "examples",
    "input_samples",
    "cmu_arctic_us_aew_a0001.wav",
)


def white_noise(snr):
    np.random.seed(0)
    noisy_signal, signal, noise, fs = create_noisy_signal(signal_fp, snr=snr)
    _snr = 20 * np.log10(rms(signal) / rms(noise))
    err = abs(snr - _snr)
    return err, noisy_signal, fs


class TestCreateNoisySignal(TestCase):
    def test_snr_error(self):
        snr_test = 0
        res = white_noise(snr_test)
        self.assertTrue(res[0] < tol)

    def test_offset(self):
        snr, offset = 5, 0.5
        noisy_signal, signal, noise, fs = create_noisy_signal(
            signal_fp, snr=snr, offset=offset
        )
        offset_samp = int(offset * fs)
        n_samples = len(wavfile.read(signal_fp)[1]) + offset_samp

        # noise only during the offset, then the signal at the requested SNR
        for x in [noisy_signal, signal, noise]:
            self.assertEqual(x.shape, (n_samples,))
        self.assertTrue(np.all(signal[:offset_samp] == 0))
        _snr = 20 * np.log10(rms(signal[offset_samp:]) / rms(noise[offset_samp:]))
        self.assertTrue(abs(snr - _snr) < tol)
        mix = signal + noise
        np.testing.assert_allclose(noisy_signal, mix - mix.mean(), atol=1e-6)


if __name__ == "__main__":
    snr = 0
    err, noisy_signal, fs = white_noise(snr)
    print("SNR error: {}".format(err))

    # write to WAV, need to cast to `np.float32` for float values
    # see table here: https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.write.html
    wavfile.write(
        "noisy_signal_{}dB.wav".format(snr), fs, noisy_signal.astype(np.float32)
    )
