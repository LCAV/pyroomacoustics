import numpy as np
import pytest
from scipy.linalg import solve_toeplitz

import pyroomacoustics as pra


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("b_shape", [(6,), (6, 3)])
def test_levinson(is_complex, b_shape):
    rng = np.random.default_rng(0)
    x, b = rng.standard_normal(64), rng.standard_normal(b_shape)
    if is_complex:
        x = x + 1j * rng.standard_normal(64)
        b = b + 1j * rng.standard_normal(b_shape)

    # biased autocorrelation, the first column of a positive definite matrix
    r = np.array([np.vdot(x[: 64 - k], x[k:]) for k in range(6)]) / 64

    expected = solve_toeplitz((r, r.conj()), b)
    np.testing.assert_allclose(pra.levinson(r, b), expected, atol=1e-12)
