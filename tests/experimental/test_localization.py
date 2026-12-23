import numpy as np
import pytest

import pyroomacoustics as pra


@pytest.mark.parametrize("interp", [1, 4])
@pytest.mark.parametrize("len_1, len_2", [(50, 50), (100, 30)])
def test_tdoa_all_lags(len_1, len_2, interp):
    lags = np.arange(-(len_2 - 1), len_1)
    delays = []

    for lag in lags:
        # two unit impulses that are `lag` samples apart
        x1, x2 = np.zeros(len_1), np.zeros(len_2)
        x1[max(lag, 0)] = 1.0
        x2[max(-lag, 0)] = 1.0
        delays.append(pra.experimental.tdoa(x1, x2, interp=interp, fs=1))

    np.testing.assert_allclose(delays, lags)
