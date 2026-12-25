import numpy as np
import pytest

from pyroomacoustics.adaptive import BlockLMS


@pytest.mark.parametrize("block_size", [1, 4])
@pytest.mark.parametrize("normalized", [False, True])
def test_single_tap_adapts_across_multiple_blocks(block_size, normalized):
    samples = np.array([1, -2, 0, 0.5, 1.5, -1, 0.25, 2])
    desired = 0.75 * samples
    mu = 0.1
    adaptive_filter = BlockLMS(1, mu=mu, L=block_size, nlms=normalized)

    gain = 0.0
    for i, (sample, reference) in enumerate(zip(samples, desired), start=1):
        adaptive_filter.update(sample, reference)
        if i % block_size == 0:
            block = samples[i - block_size : i]
            residual = desired[i - block_size : i] - gain * block
            if normalized:
                nonzero = block != 0
                gradient = np.sum(residual[nonzero] / block[nonzero])
            else:
                gradient = np.dot(block, residual)
            gain += mu * gradient
        np.testing.assert_allclose(adaptive_filter.w, [gain])
