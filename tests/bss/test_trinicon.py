from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import fftconvolve

import pyroomacoustics as pra

# We use several sound samples for each source to have a long enough length
wav_root = Path(__file__).parent / "../../"
wav_files = [
    [
        wav_root / "examples/input_samples/cmu_arctic_us_axb_a0004.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_axb_a0005.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_axb_a0006.wav",
    ],
    [
        wav_root / "examples/input_samples/cmu_arctic_us_aew_a0001.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_aew_a0002.wav",
        wav_root / "examples/input_samples/cmu_arctic_us_aew_a0003.wav",
    ],
]


def _make_mixture():
    np.random.seed(0)
    pra.random.seed(0)
    room_dim = [8, 9, 3]
    room = pra.ShoeBox(room_dim, fs=16000, max_order=0, sigma2_awgn=1e-8)

    signals = [
        np.concatenate([wavfile.read(f)[1].astype(np.float32) for f in source_files])
        for source_files in wav_files
    ]
    delays = [1.0, 0.0]
    locations = [[2.5, 3, 1.5], [2.5, 6, 1.5]]

    for sig, d, loc in zip(signals, delays, locations):
        room.add_source(loc, signal=np.zeros_like(sig), delay=d)

    room.add_microphone_array(
        pra.MicrophoneArray(np.c_[[6.5, 4.39, 1.5], [6.5, 4.51, 1.5]], fs=room.fs)
    )
    room.compute_rir()

    separate_recordings = []
    for source, signal in zip(room.sources, signals):
        source.signal[:] = signal
        room.simulate()
        separate_recordings.append(room.mic_array.signals.copy())
        source.signal[:] = 0.0

    separate_recordings = np.array(separate_recordings)
    mics_signals = np.sum(separate_recordings, axis=0)
    return separate_recordings, mics_signals


def _compute_sir_improvement(w, separate_recordings):
    """Compute mean SIR improvement (dB) of learned demixing filters on second half."""
    L = w.shape[2]
    ref = separate_recordings[:, :, separate_recordings.shape[2] // 2 :]

    sir_in = np.array(
        [
            10.0 * np.log10(np.var(ref[0, 0]) / np.var(ref[1, 0])),
            10.0 * np.log10(np.var(ref[1, 1]) / np.var(ref[0, 1])),
        ]
    )

    y_comp = np.zeros((2, 2, ref.shape[2] - L + 1))
    for q in range(2):
        for a in range(2):
            for p in range(w.shape[0]):
                y_comp[q, a] += fftconvolve(ref[a, p], w[p, q], mode="valid")

    sir_direct = np.array(
        [
            10.0 * np.log10(np.var(y_comp[0, 0]) / np.var(y_comp[0, 1])),
            10.0 * np.log10(np.var(y_comp[1, 1]) / np.var(y_comp[1, 0])),
        ]
    )
    sir_swap = np.array(
        [
            10.0 * np.log10(np.var(y_comp[0, 1]) / np.var(y_comp[0, 0])),
            10.0 * np.log10(np.var(y_comp[1, 0]) / np.var(y_comp[1, 1])),
        ]
    )
    sir_out = sir_direct if sir_direct.mean() >= sir_swap.mean() else sir_swap
    return float(np.mean(sir_out - sir_in))


def test_trinicon():
    """Verify TRINICON runs cleanly and achieves substantial SIR improvement."""
    L = 1024
    separate_recordings, mics_signals = _make_mixture()

    y, w = pra.bss.trinicon(mics_signals, filter_length=L, return_filters=True)

    assert y.shape == (2, mics_signals.shape[1])
    assert w.shape == (2, 2, L)
    assert np.all(np.isfinite(y))
    assert np.all(np.isfinite(w))

    mean_sir_gain = _compute_sir_improvement(w, separate_recordings)
    assert (
        mean_sir_gain > 8.0
    ), f"Expected > 8.0 dB SIR gain, got {mean_sir_gain:.2f} dB"


def test_trinicon_scale_invariance():
    """Output and learned filters should be invariant to input amplitude scaling."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 20000))

    y1, w1 = pra.bss.trinicon(x, filter_length=128, return_filters=True)
    y2, w2 = pra.bss.trinicon(x * 1e-6, filter_length=128, return_filters=True)

    np.testing.assert_allclose(w1, w2, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(y1 * 1e-6, y2, atol=1e-18, rtol=1e-12)


def test_trinicon_fixed_filter_exact_convolution():
    """With mu=0, overlap-save filtering matches exact linear convolution."""
    rng = np.random.default_rng(42)
    P, Q, L, n_samples = 3, 2, 64, 5003  # non-multiple length
    x = rng.standard_normal((P, n_samples))
    w0 = rng.standard_normal((P, Q, L))

    y, w = pra.bss.trinicon(
        x, w0=w0, mu=0.0, block_length=128, n_blocks=4, return_filters=True
    )

    y_ref = np.zeros((Q, n_samples))
    for q in range(Q):
        for p in range(P):
            y_ref[q] += np.convolve(x[p], w0[p, q])[:n_samples]

    assert y.shape == (Q, n_samples)
    np.testing.assert_allclose(w, w0, atol=0.0)
    np.testing.assert_allclose(y, y_ref, atol=1e-12, rtol=1e-12)


def test_trinicon_edge_cases():
    """Cover zero signal, short input, L=1, overdetermined P=4, and w0 continuation."""
    rng = np.random.default_rng(7)

    # Zero input
    y_zero, w_zero = pra.bss.trinicon(
        np.zeros((2, 1000)), filter_length=64, return_filters=True
    )
    assert y_zero.shape == (2, 1000)
    assert np.all(y_zero == 0.0)
    assert np.all(np.isfinite(w_zero))

    # Input shorter than one full online block
    x_short = rng.standard_normal((2, 300))
    y_short = pra.bss.trinicon(x_short, filter_length=64, n_blocks=4)
    assert y_short.shape == (2, 300)
    assert np.all(np.isfinite(y_short))

    # Single-tap filter (L=1)
    x_l1 = rng.standard_normal((2, 200))
    y_l1 = pra.bss.trinicon(x_l1, filter_length=1, block_length=16, n_blocks=4)
    assert y_l1.shape == (2, 200)
    assert np.all(np.isfinite(y_l1))

    # Overdetermined (P=4 microphones) + warm start with w0
    x_p4 = rng.standard_normal((4, 3000))
    y_p4, w_p4 = pra.bss.trinicon(
        x_p4, filter_length=64, n_blocks=4, return_filters=True
    )
    assert y_p4.shape == (2, 3000)
    assert w_p4.shape == (4, 2, 64)
    y_p4_cont = pra.bss.trinicon(x_p4, w0=w_p4, n_blocks=4)
    assert y_p4_cont.shape == (2, 3000)
    assert np.all(np.isfinite(y_p4_cont))

    # Invalid inputs
    with pytest.raises(ValueError):
        pra.bss.trinicon(np.zeros((1, 100)))
    with pytest.raises(ValueError):
        pra.bss.trinicon(np.zeros((2, 100)), w0=np.zeros((3, 2, 16)))


if __name__ == "__main__":
    separate_recordings, mics_signals = _make_mixture()
    y, w = pra.bss.trinicon(mics_signals, filter_length=1024, return_filters=True)
    sir_gain = _compute_sir_improvement(w, separate_recordings)
    print(f"Mean SIR improvement: {sir_gain:.2f} dB")
