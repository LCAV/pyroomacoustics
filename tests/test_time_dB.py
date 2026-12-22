"""
Tests for ``pyroomacoustics.utilities.time_dB``.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra


def test_time_dB():
    rng = np.random.default_rng(0)
    signal = rng.integers(-(2**15), 2**15, size=1000)

    pra.time_dB(signal, 16000)
    labels = [t.get_text() for t in plt.gca().get_yticklabels()]
    plt.close("all")

    # 16 bits: 0 dB (full scale) down to -80 dB, mirrored for the negative half
    assert labels == ["0", "-20", "-40", "-60", "-80", "-80", "-60", "-40", "-20", "0"]
