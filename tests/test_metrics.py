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


@pytest.mark.parametrize(
    ("t_min", "t_max", "bandwidth"),
    [(0, 0.5, 400), (0.016, 0.24, 719), (0.032, 0.28, 48000)],
)
def test_sweeping_echo_measure_matches_dense_frequency_mask(t_min, t_max, bandwidth):
    from scipy.signal.windows import hann

    fs = 16000
    rng = np.random.default_rng(20261220)
    rir = rng.standard_normal(6000) * np.linspace(1, 0, 6000)
    spectrum = pra.transform.stft.analysis(
        rir, 512, 256, win=hann(512), zp_back=4096 - 512
    )
    n_frames = spectrum.shape[0]
    t = np.arange(n_frames) * 256 / fs
    f = np.fft.rfftfreq(4096, d=1 / fs)
    t_mesh, f_mesh = np.meshgrid(t, f)
    low = int(np.floor(4096 / fs * 50))
    high = int(np.ceil(4096 / fs * (0.9 * fs / 2)))
    phi = np.empty(spectrum.shape)
    for k in range(n_frames):
        norm_factor = np.sum(np.power(np.abs(spectrum[k, low:high]), 2))
        phi[k] = np.abs(spectrum[k]) / np.sqrt(norm_factor)

    amplitudes = []
    for slope in np.linspace(5000, 150000, 500):
        centers = t_mesh * slope
        mask = (
            (t_mesh > t_min)
            & (t_mesh < t_max)
            & (f_mesh > centers - bandwidth / 2)
            & (f_mesh < centers + bandwidth / 2)
        )
        amplitudes.append(np.mean(phi[mask.T]))
    magnitudes = np.abs(amplitudes)
    expected = np.exp(np.mean(np.log(magnitudes))) / np.mean(magnitudes)
    actual = pra.metrics.sweeping_echo_measure(rir, fs, t_min, t_max, bandwidth)
    np.testing.assert_equal(actual, expected)


def test_sweeping_echo_measure_uses_all_frequencies():
    """A sweep is detected in the upper half of the spectrum too."""
    fs = 16000
    slope = 80000  # Hz / s
    t = np.arange(fs // 2) / fs
    rng = np.random.default_rng(0)
    noise = 0.1 * rng.standard_normal(t.shape[0])
    sweep = np.sin(np.pi * slope * t**2)
    freq = slope * t  # instantaneous frequency of the sweep
    sweep[(freq < fs / 4) | (freq > fs / 2)] = 0.0

    ssf_noise = pra.metrics.sweeping_echo_measure(noise, fs)
    ssf_sweep = pra.metrics.sweeping_echo_measure(noise + sweep, fs)
    assert ssf_noise > 0.99
    assert ssf_sweep < 0.95


def test_sweeping_echo_measure_empty_time_window_has_same_nan_behavior():
    t = np.arange(4096)
    rir = np.cos(t * 0.39)
    with np.errstate(invalid="ignore"):
        with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
            result = pra.metrics.sweeping_echo_measure(rir, 16000, t_min=1, t_max=1)
    assert np.isnan(result)


@pytest.mark.parametrize("parameter", ["fb", "t_max"])
def test_sweeping_echo_measure_keeps_broadcastable_bounds(parameter):
    from scipy.signal.windows import hann

    fs = 16000
    rng = np.random.default_rng(20261220)
    rir = rng.standard_normal(6000) * np.linspace(1, 0, 6000)
    n_frames = pra.transform.stft.analysis(
        rir, 512, 256, win=hann(512), zp_back=4096 - 512
    ).shape[0]
    scalar_bounds = {"t_max": 0.14, "fb": 400.0}
    broadcastable_bounds = scalar_bounds.copy()
    shape = n_frames if parameter == "fb" else (1, n_frames)
    broadcastable_bounds[parameter] = np.full(shape, scalar_bounds[parameter])

    expected = pra.metrics.sweeping_echo_measure(rir, fs, **scalar_bounds)
    actual = pra.metrics.sweeping_echo_measure(rir, fs, **broadcastable_bounds)
    np.testing.assert_equal(actual, expected)


if __name__ == "__main__":
    test_median()
