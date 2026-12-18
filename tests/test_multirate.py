import numpy as np
import pytest

from pyroomacoustics import multirate


@pytest.mark.parametrize("p,q", [(2, 1), (1, 2), (3, 2), (2, 3), (4, 6), (3, 3)])
def test_resample_length_and_sine(p, q):
    t = np.arange(200)
    x = np.cos(2 * np.pi * 0.02 * t)

    y = multirate.resample(x, p, q)

    expected_len = (len(x) * p) // q
    assert y.shape == (expected_len,)

    t_new = np.arange(expected_len) * q / p
    ref = np.cos(2 * np.pi * 0.02 * t_new)
    interior = slice(30, -30)
    corr = np.corrcoef(y[interior], ref[interior])[0, 1]
    assert corr > 0.98
    assert np.isclose(np.std(y[interior]) / np.std(ref[interior]), 1.0, atol=0.2)


@pytest.mark.parametrize("p,q", [(2, 1), (1, 2), (3, 2)])
def test_resample_impulse_alignment(p, q):
    x = np.zeros(100)
    x[50] = 1.0

    y = multirate.resample(x, p, q)

    assert np.argmax(y) == (50 * p) // q


def test_resample_identity_returns_copy():
    x = np.array([1.0, -2.0, 3.0, -4.0])
    y = multirate.resample(x, 4, 4)

    assert np.array_equal(y, x)
    assert y is not x
