"""
Tests the mixing function of ``Room.simulate``
"""

import unittest

import numpy as np
from scipy.signal import fftconvolve

import pyroomacoustics as pra

e_abs = 1.0 - (1.0 - 0.25) ** 2
room = pra.ShoeBox([9, 5, 4], fs=16000, materials=pra.Material(e_abs), max_order=15)

# three microphones
room.add_microphone_array(
    pra.MicrophoneArray(
        np.c_[
            [4.3, 2.1, 1.8],
            [2.5, 1.7, 1.2],
            [6.5, 3.9, 0.9],
        ],
        room.fs,
    )
)

# add two sources (1 target, 1 interferer)
room.add_source([3.1, 1.5, 2.1], signal=np.random.randn(room.fs * 5))
room.add_source([5.8, 3.3, 3.1], signal=np.random.randn(room.fs * 3), delay=1.0)

# the extra arguments are given in a dictionary
mix_kwargs = {
    "snr": 30,  # SNR target is 30 decibels
    "sir": 10,  # SIR target is 10 decibels
    "n_src": 2,
    "n_tgt": 1,
    "ref_mic": 1,
}


def callback_mix(premix, snr=0, sir=0, ref_mic=0, n_src=None, n_tgt=None):
    # first normalize all separate recording to have unit power at microphone one
    p_mic_ref = np.std(premix[:, ref_mic, :], axis=1)
    premix /= p_mic_ref[:, None, None]

    # now compute the power of interference signal needed to achieve desired SIR
    sigma_i = np.sqrt(10 ** (-sir / 10) / (n_src - n_tgt))
    premix[n_tgt:n_src, :, :] *= sigma_i

    # compute noise variance
    sigma_n = np.sqrt(10 ** (-snr / 10))

    # Mix down the recorded signals
    mix = np.sum(premix[:n_src, :], axis=0) + sigma_n * np.random.randn(
        *premix.shape[1:]
    )

    return mix


class TestRoomMix(unittest.TestCase):
    def test_mix(self):
        # Run the simulation
        premix = room.simulate(
            callback_mix=callback_mix,
            callback_mix_kwargs=mix_kwargs,
            return_premix=True,
        )
        mics_signals = room.mic_array.signals

        # recover the noise signal
        i_ref = mix_kwargs["ref_mic"]
        noise = mics_signals[i_ref, :] - np.sum(premix[:, i_ref, :], axis=0)
        noise_pwr = np.var(noise)

        premix_ref_pwr = np.var(premix[:, i_ref, :], axis=1)

        tgt_pwr = np.sum(premix_ref_pwr[: mix_kwargs["n_tgt"]])
        int_pwr = np.sum(premix_ref_pwr[mix_kwargs["n_tgt"] :])
        snr = 10 * np.log10(1.0 / noise_pwr)
        sir = 10 * np.log10(tgt_pwr / int_pwr)

        print("SNR", snr)
        print("SIR", sir)

        self.assertTrue(
            all(
                [
                    abs(snr - mix_kwargs["snr"]) < 5e-2,
                    abs(sir - mix_kwargs["sir"]) < 5e-2,
                ]
            )
        )


def test_simulate_batched_fft_matches_fftconvolve_and_dtypes():
    """Batched FFT convolution in Room.simulate matches per-pair fftconvolve across dtypes."""
    rng = np.random.default_rng(42)
    fs = 16000
    sig1 = rng.standard_normal(4000).astype(np.float64)
    sig2 = rng.standard_normal(3200).astype(np.float64)

    sim_room = pra.ShoeBox(
        [6.0, 5.0, 3.0],
        fs=fs,
        max_order=6,
        materials=pra.Material("hard_surface"),
        air_absorption=True,
    )
    sim_room.add_source([1.5, 2.0, 1.5], signal=sig1, delay=0.0)
    sim_room.add_source([4.5, 3.0, 1.8], signal=sig2, delay=0.025)
    sim_room.add_microphone_array(
        np.array([[3.0, 3.2, 3.4], [2.5, 2.5, 2.5], [1.5, 1.5, 1.5]])
    )
    premix = sim_room.simulate(return_premix=True)

    S, M, _ = premix.shape
    ref = np.zeros_like(premix)
    for m in range(M):
        for s in range(S):
            sig = sim_room.sources[s].signal
            d = int(np.floor(sim_room.sources[s].delay * fs))
            h = sim_room.rir[m][s]
            ref[s, m, d : d + len(sig) + len(h) - 1] += fftconvolve(h, sig)

    assert np.allclose(premix, ref, atol=1e-11, rtol=1e-11)

    # Also verify float32, int16, and Python list signals with M=1
    for sig_in in [
        sig1.astype(np.float32),
        (sig1 * 1000).astype(np.int16),
        sig1[:500].tolist(),
    ]:
        r = pra.ShoeBox(
            [4.0, 4.0, 3.0], fs=fs, max_order=2, materials=pra.Material(0.2)
        )
        r.add_source([1.0, 1.0, 1.5], signal=sig_in).add_microphone([2.5, 2.5, 1.5])
        pm = r.simulate(return_premix=True)
        expected = fftconvolve(r.rir[0][0], np.asarray(sig_in))
        assert np.allclose(pm[0, 0, : len(expected)], expected, atol=1e-3, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
