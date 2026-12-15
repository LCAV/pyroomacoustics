"""Windows are compared against the scipy.signal.windows reference.

``symmetric`` corresponds to ``sym=True`` and ``asymmetric`` to the periodic
``sym=False`` variant.
"""

import numpy as np
import pytest
from scipy.signal import windows as sw

import pyroomacoustics as pra

REFERENCES = {
    "hann": sw.hann,
    "hamming": sw.hamming,
    "blackman": sw.blackman,
    "blackman_harris": sw.blackmanharris,
    "flattop": sw.flattop,
    "bart": sw.bartlett,
}


@pytest.mark.parametrize("N", [3, 8, 17, 64])
@pytest.mark.parametrize("flag,sym", [("symmetric", True), ("asymmetric", False)])
@pytest.mark.parametrize("name", sorted(REFERENCES))
def test_window_matches_scipy(name, flag, sym, N):
    w = getattr(pra.windows, name)(N, flag=flag)
    np.testing.assert_allclose(w, REFERENCES[name](N, sym=sym), atol=1e-7)


@pytest.mark.parametrize("N", [8, 17, 64])
def test_bart_hann_matches_scipy(N):
    # scipy only provides the symmetric variant; the periodic one is its
    # first N samples of the N+1 point window
    np.testing.assert_allclose(
        pra.windows.bart_hann(N, flag="symmetric"), sw.barthann(N), atol=1e-7
    )
    np.testing.assert_allclose(
        pra.windows.bart_hann(N, flag="asymmetric"), sw.barthann(N + 1)[:N], atol=1e-7
    )
