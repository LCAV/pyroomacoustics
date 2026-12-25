import numpy as np

from pyroomacoustics.doa.detect_peaks import detect_peaks


def test_peaks_next_to_nan_are_ignored():
    x = [0, 3, 0, 2, np.nan, 2, 0, 1, 0]
    np.testing.assert_array_equal(detect_peaks(x), [1, 7])


def test_peaks_without_nan():
    x = [0, 3, 0, 2, 0, 2, 0, 1, 0]
    np.testing.assert_array_equal(detect_peaks(x), [1, 3, 5, 7])
