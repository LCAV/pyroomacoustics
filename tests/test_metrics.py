import io
import subprocess

import numpy as np
import pytest
from scipy.stats import norm as _norm

import pyroomacoustics as pra


def test_median():
    # simple tests
    x = np.arange(1, 11)
    m = pra.median(x)
    assert m == 5.5

    x = np.arange(1, 12)
    m = pra.median(x)
    assert m == 6

    # test dimensions
    x = np.random.rand(10, 9, 8)

    m, ci = pra.median(x, alpha=0.05)
    assert m.shape == (10, 9)
    assert ci.shape == (2, 10, 9)

    m, ci = pra.median(x, alpha=0.05, axis=1)
    assert m.shape == (10, 8)
    assert ci.shape == (2, 10, 8)

    m, ci = pra.median(x, alpha=0.05, axis=1, keepdims=True)
    assert m.shape == (10, 1, 8)
    assert ci.shape == (2, 10, 1, 8)

    # Now test statistical property of the confidence interval
    np.random.seed(0)  # fix this for repeatable outcome
    R = 200
    N = [10, 100, 1000]
    alpha = [0.05, 0.01]

    from scipy.stats import uniform

    dist = uniform()
    true_median = dist.median()

    for n in N:
        for a in alpha:
            failures = np.zeros(R, dtype=bool)

            for r in range(R):
                x = dist.rvs(size=n)
                m, ci = pra.median(x, alpha=a)

                if true_median < m + ci[0] or m + ci[1] < true_median:
                    failures[r] = 1

            assert sum(failures) / R <= 1.2 * a  # allow some slack for realizations


def test_itakura_saito():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1024)

    assert np.isclose(pra.itakura_saito(x, x, sigma2_n=0.0), 0.0)

    expected = 0.25 - np.log(0.25) - 1.0
    assert np.isclose(pra.itakura_saito(x, 2.0 * x, sigma2_n=0.0), expected)

    with pytest.raises(ValueError, match="same length"):
        pra.itakura_saito(x, x[:512], sigma2_n=0.0)


def test_pesq(tmp_path, monkeypatch):
    ref = tmp_path / "ref.wav"
    deg = tmp_path / "deg.wav"
    ref.write_bytes(b"")
    deg.write_bytes(b"")

    def make_popen(line):
        class FakeProcess:
            def __init__(self, args, stdout=None, text=False, universal_newlines=False):
                use_text = bool(text or universal_newlines)
                self.stdout = (
                    io.StringIO(line) if use_text else io.BytesIO(line.encode("utf-8"))
                )

            def poll(self):
                return 0

        return FakeProcess

    monkeypatch.setattr(
        subprocess,
        "Popen",
        make_popen("P.862 Prediction (Raw MOS, MOS-LQO):  = 3.456\t3.789\n"),
    )
    vals = pra.pesq(str(ref), str(deg), Fs=8000, wb=False)
    assert np.allclose(vals, np.array([[3.456], [3.789]]))

    monkeypatch.setattr(
        subprocess,
        "Popen",
        make_popen("P.862.2 Prediction (MOS-LQO):  = 4.123\r\n"),
    )
    vals_wb = pra.pesq(str(ref), [str(deg)], Fs=16000, wb=True)
    assert np.allclose(vals_wb, np.array([[0.0], [4.123]]))


if __name__ == "__main__":
    test_median()
