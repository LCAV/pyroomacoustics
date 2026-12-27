"""Integer WAV samples should be widened before computing their power."""

import numpy as np
import pytest
from scipy.io import wavfile

import pyroomacoustics as pra
from pyroomacoustics.utilities import normalize_pwr, rms


@pytest.fixture(params=[np.int16, np.int32, np.float32])
def wav_signals(tmp_path, request):
    dtype = request.param
    scale = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.0
    signals = []
    for name, values in [
        ("source", [0.50, -0.64, 0.55, -0.40]),
        ("reference", [0.25, -0.75, 0.67, -0.31]),
    ]:
        samples = (scale * np.array(values)).astype(dtype)
        path = tmp_path / f"{name}.wav"
        wavfile.write(path, 16000, samples)
        rate, data = wavfile.read(path)
        assert rate == 16000
        assert data.dtype == dtype
        signals.append(data)
    return signals


def _float_power(data):
    return np.mean(np.square(data.astype(np.float64)))


def test_rms_of_wav_samples(wav_signals):
    signal, _ = wav_signals
    assert rms(signal) == pytest.approx(np.sqrt(_float_power(signal)))


def test_normalize_power_of_wav_samples(wav_signals):
    signal, reference = wav_signals
    gain = np.sqrt(_float_power(reference) / _float_power(signal))
    normalized = normalize_pwr(signal, reference)
    assert _float_power(normalized) == pytest.approx(_float_power(reference))
    np.testing.assert_allclose(normalized, signal.astype(np.float64) * gain, rtol=3e-7)


@pytest.mark.parametrize("dtype", [np.float64, np.int16])
def test_direct_snr_of_simulated_signals(dtype):
    rng = np.random.default_rng(0)
    mic = [2, 2, 1]
    room = pra.AnechoicRoom(3, fs=16000, sigma2_awgn=4.0)
    for position, scale in [([1, 1, 1], 300), ([3, 4, 1], 3000)]:
        signal = scale * rng.standard_normal(4000)
        room.add_source(position, signal=signal.astype(dtype))
    room.add_microphone(mic)

    # signal of each source at the microphone, without noise
    premix = room.simulate(return_premix=True)[:, 0]
    snr = np.sum(premix**2, axis=1) / 4000 / room.sigma2_awgn

    for source in range(2):
        assert room.direct_snr(mic, source) == pytest.approx(snr[source], rel=0.05)


def test_python_sequence_and_unsigned_pcm():
    seq_src = [30000, -32768, 16000, -24000]
    seq_ref = [15000, -16384, 8000, -12000]
    assert rms(seq_src) == pytest.approx(np.sqrt(_float_power(np.asarray(seq_src))))
    normalized = normalize_pwr(seq_src, seq_ref)
    assert _float_power(normalized) == pytest.approx(_float_power(np.asarray(seq_ref)))

    u8 = np.array([0, 200, 255, 128], dtype=np.uint8)
    assert rms(u8) == pytest.approx(np.sqrt(_float_power(u8)))
