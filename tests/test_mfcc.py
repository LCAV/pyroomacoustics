"""
Tests for ``pyroomacoustics.acoustics.mfcc``.
"""

import numpy as np
from scipy.fft import dct

import pyroomacoustics as pra


def test_mfcc_matches_definition():
    L, M, fs, n_frames = 128, 14, 8000, 5
    x = np.random.default_rng(0).standard_normal(n_frames * L)

    # with hop == L, the frames are the consecutive blocks of L samples
    C = pra.mfcc(x, L=L, hop=L, M=M, fs=fs)

    # log mel energies of the frames followed by a DCT-II
    # (Huang, Acero, Hon, Spoken Language Processing, 2001, 6.5.2)
    power = np.abs(np.fft.rfft(x.reshape(n_frames, L), axis=1)) ** 2
    H = pra.melfilterbank(M, L, fs=fs)
    C_ref = dct(np.log(H @ power.T), type=2, axis=0)

    assert C.shape == (M, n_frames)
    np.testing.assert_allclose(C, C_ref, rtol=1e-7, atol=1e-10)
