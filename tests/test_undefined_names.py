import matplotlib
import numpy as np
import pytest

import pyroomacoustics as pra
from pyroomacoustics.datasets.timit import Word
from pyroomacoustics.doa.plotters import sph_plot_diracs

matplotlib.use("Agg")


@pytest.fixture
def plt():
    import matplotlib.pyplot as plt

    yield plt
    plt.close("all")


def test_compare_plot(plt):
    signal = np.random.randn(16000)
    pra.compare_plot(signal, signal[::-1], 16000, title1="a", title2="b")

    ax = plt.gcf().axes[2]
    assert ax.get_xlim() == (0.0, 1.0)
    assert ax.get_ylim() == (0.0, 8000.0)
    plt.gcf().canvas.draw()


def test_spectrum(plt):
    pra.spectrum(np.random.randn(16000), 16000, 512)
    plt.gcf().canvas.draw()


def test_sph_plot_diracs_title(plt):
    sph_plot_diracs(np.array([1.0]), np.array([1.0]), title_str="title")

    assert plt.gcf().axes[0].get_title() == "title"


def test_timit_word_mfcc():
    signal = np.random.randn(16000)
    word = Word("word", [0, 16000], signal, 16000)
    word.mfcc()

    np.testing.assert_allclose(
        word.features, pra.mfcc(signal, L=1024, hop=512, fs=16000)
    )


def test_regrid_without_values():
    with pytest.warns(UserWarning, match="data missing"):
        assert pra.doa.GridSphere(100).regrid() is None
