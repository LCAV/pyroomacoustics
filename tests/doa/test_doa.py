# @version: 1.0  date: 2017/06/20 by Robin Scheibler
# @author: robin.scheibler@epfl.ch, ivan.dokmanic@epfl.ch, sidney.barthe@epfl.ch
# @copyright: EPFL-IC-LCAV 2017

import unittest

import numpy as np
from scipy.signal import fftconvolve

import pyroomacoustics as pra

# fix the RNG seed for repeatability
np.random.seed(0)

# Location of original source
azimuth = 61.0 / 180.0 * np.pi  # 60 degrees
tol = 0.3 / 180.0 * np.pi  # 0.3 degrees tolerance for the test

# algorithms parameters
c = 343.0
fs = 16000
nfft = 256
freq_bins = np.arange(5, 60)

# circular microphone array, 12 mics, radius 15 cm
R = pra.circular_2D_array([0, 0], 12, 0.0, 0.15)

# propagation filter bank
propagation_vector = -np.array([np.cos(azimuth), np.sin(azimuth)])
delays = np.dot(R.T, propagation_vector) / c * fs  # in fractional samples
filter_bank = pra.fractional_delay_filter_bank(delays)

# we use a white noise signal for the source
x = np.random.randn((nfft // 2 + 1) * nfft)

# convolve the source signal with the fractional delay filters
# to get the microphone input signals
mic_signals = np.array([fftconvolve(x, filter, mode="same") for filter in filter_bank])
X = pra.transform.stft.analysis(mic_signals.T, nfft, nfft // 2, win=np.hanning(nfft))
X = np.swapaxes(X, 2, 0)


class TestDOA(unittest.TestCase):
    def test_music(self):
        doa = pra.doa.algorithms["MUSIC"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_normmusic(self):
        doa = pra.doa.algorithms["NormMUSIC"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_srp_phat(self):
        doa = pra.doa.algorithms["SRP"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_srp_phat_2ch(self):
        """
        Tests that the cost function of SRP is properly computed (PR #197)

        This checks for the presence of a bug that was detected in PR #197.
        """
        doa = pra.doa.algorithms["SRP"](R[:, :2], fs, nfft, c=c)
        i_freq = 10
        doa.locate_sources(X[:2, :, :], freq_bins=freq_bins[i_freq : i_freq + 1])
        std_val = np.std(doa.grid.values)
        self.assertTrue(std_val > 1e-10)

    def test_cssm(self):
        doa = pra.doa.algorithms["CSSM"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_tops(self):
        doa = pra.doa.algorithms["TOPS"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_tops_freq_bins(self):
        """
        Tests that TOPS does not depend on where the frequency bins start or on
        their spacing
        """
        for bins in [np.arange(20, 60), np.arange(32, 48), np.arange(8, 60, 4)]:
            doa = pra.doa.algorithms["TOPS"](R, fs, nfft, c=c)
            doa.locate_sources(X, freq_bins=bins)
            self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_tops_two_sources(self):
        rng = np.random.default_rng(0)
        azimuths = np.radians([40.0, 150.0])

        # narrowband model of the STFT, sources and noise have shape
        # (channels, frequencies, frames)
        freq = np.arange(nfft // 2 + 1) / nfft * fs
        tau = np.array([np.cos(azimuths), np.sin(azimuths)]).T @ R / c
        steering = np.exp(2j * np.pi * freq[None, None, :] * tau[:, :, None])
        S = rng.normal(size=(2, len(freq), 200, 2)) @ [1, 1j]
        noise = rng.normal(size=(R.shape[1], len(freq), 200, 2)) @ [1, 1j]
        X_two = np.einsum("smf,sft->mft", steering, S) + 0.1 * noise

        doa = pra.doa.algorithms["TOPS"](R, fs, nfft, c=c, num_src=2)
        doa.locate_sources(X_two, num_src=2)
        error, _ = pra.doa.polar_distance(azimuths, doa.azimuth_recon)
        self.assertTrue(error < np.radians(1.5))

    def test_waves(self):
        doa = pra.doa.algorithms["WAVES"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)

    def test_frida(self):
        # FRIDA uses np.random for random initializations and rotations; seed
        # locally so test order / pytest-xdist worker partitioning cannot make
        # this test flaky.
        np.random.seed(0)
        doa = pra.doa.algorithms["FRIDA"](R, fs, nfft, c=c)
        doa.locate_sources(X, freq_bins=freq_bins)
        print("distance:", pra.doa.circ_dist(azimuth, doa.azimuth_recon))
        self.assertTrue(pra.doa.circ_dist(azimuth, doa.azimuth_recon) < tol)


def _two_sources_stft(azimuths, seed):
    """STFT of two white noise far-field sources recorded by the array ``R``."""
    rng = np.random.default_rng(seed)
    signals = 0.0
    for az in azimuths:
        delays = -np.dot(R.T, [np.cos(az), np.sin(az)]) / c * fs
        src = rng.standard_normal(40 * nfft)
        filters = pra.fractional_delay_filter_bank(delays)
        signals = signals + np.array(
            [fftconvolve(src, f, mode="same") for f in filters]
        )
    signals += 0.01 * rng.standard_normal(signals.shape)
    X = pra.transform.stft.analysis(signals.T, nfft, nfft // 2, win=np.hanning(nfft))
    return np.swapaxes(X, 2, 0)


class TestDOADroppedBands(unittest.TestCase):
    """
    CSSM and WAVES leave out the bands where the initial spectrum has fewer than
    ``num_src`` peaks. The other bands should keep their own covariance matrix.
    """

    def _check(self, algorithm):
        azimuths = np.radians([61.0, 100.0])
        X2 = _two_sources_stft(azimuths, seed=0)

        doa = pra.doa.algorithms[algorithm](R, fs, nfft, c=c, num_src=2)
        doa.locate_sources(X2, freq_bins=freq_bins)
        # make sure that this test covers the case where bands are left out
        self.assertLess(doa.num_freq, len(freq_bins))

        self.assertEqual(len(doa.azimuth_recon), 2)
        error = pra.doa.circ_dist(np.sort(doa.azimuth_recon), azimuths)
        self.assertTrue(np.all(error < np.radians(1.5)))

    def test_cssm(self):
        self._check("CSSM")

    def test_waves(self):
        self._check("WAVES")


class TestDOARepeatedCalls(unittest.TestCase):
    """
    A block where fewer than ``num_src`` peaks are found should not change the
    number of sources that are searched for in the following blocks.
    """

    def _check(self, first_block, first_bins, n_first):
        azimuths = np.radians([61.0, 190.0])
        X2 = _two_sources_stft(azimuths, seed=0)

        doa = pra.doa.algorithms["SRP"](R, fs, nfft, c=c, num_src=2)
        doa.locate_sources(first_block, freq_bins=first_bins)
        self.assertEqual(len(doa.azimuth_recon), n_first)
        self.assertEqual(doa.num_src, 2)

        doa.locate_sources(X2, freq_bins=freq_bins)
        self.assertEqual(len(doa.azimuth_recon), 2)
        error = pra.doa.circ_dist(np.sort(doa.azimuth_recon), azimuths)
        self.assertTrue(np.all(error < np.radians(2.5)))

    def test_after_silent_block(self):
        silence = np.zeros((R.shape[1], nfft // 2 + 1, 10), dtype=complex)
        self._check(silence, freq_bins, n_first=0)

    def test_after_merged_sources(self):
        # at low frequencies, SRP sees these two sources as a single peak
        X_close = _two_sources_stft(np.radians([100.0, 130.0]), seed=1)
        self._check(X_close, np.arange(3, 8), n_first=1)


if __name__ == "__main__":
    """
    algo_names = sorted(pra.doa.algorithms.keys())

    for algo_name in algo_names:
        doa = pra.doa.algorithms[algo_name](R, fs, nfft, c=c, max_four=4)
        doa.locate_sources(X, freq_bins=freq_bins)
        print(
            algo_name,
            doa.azimuth_recon / np.pi * 180.0,
            pra.doa.circ_dist(azimuth, doa.azimuth_recon) / np.pi * 180.0,
        )
    """

    unittest.main()
