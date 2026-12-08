import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.adaptive.data_structures import Buffer


def test_buffer_flush_zero_is_noop():
    buf = Buffer(length=4)
    for v in [1.0, 2.0, 3.0]:
        buf.push(v)
    buf.flush(0)
    assert buf.size() == 3
    np.testing.assert_array_equal(buf.top(3), [3.0, 2.0, 1.0])


def test_block_rls_desired_buffer_stays_bounded():
    rng = np.random.default_rng(0)
    length, block = 4, 8
    target = np.array([0.5, -0.2, 0.1, 0.05])
    x = rng.normal(size=200 * block)
    d = np.convolve(x, target)[: len(x)]

    rls = pra.adaptive.BlockRLS(length, lmbd=0.99, delta=0.01, L=block)
    for x_n, d_n in zip(x, d):
        rls.update(x_n, d_n)
        assert rls.d.size() <= block
        assert rls.x.size() <= length + block - 1

    # the internal storage must not grow with the number of samples processed
    assert rls.d.len <= 2 * block
    np.testing.assert_allclose(rls.w, target, atol=1e-6)
