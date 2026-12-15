# -*- coding: utf-8 -*-
"""
DOA Algorithms
==============

This example demonstrates how to use the DOA object to perform direction of arrival
finding in 2D using one of several algorithms:

- MUSIC [1]_
- SRP-PHAT [2]_
- CSSM [3]_
- WAVES [4]_
- TOPS [5]_
- FRIDA [6]_

.. [1] R. Schmidt, *Multiple emitter location and signal parameter estimation*,
    IEEE Trans. Antennas Propag., Vol. 34, Num. 3, pp 276--280, 1986

.. [2] J. H. DiBiase, *A high-accuracy, low-latency technique for talker localization
    in reverberant environments using microphone arrays*, PhD Thesis, Brown University, 2000

.. [3] H. Wang, M. Kaveh, *Coherent signal-subspace processing for the detection and
    estimation of angles of arrival of multiple wide-band sources*, IEEE Trans. Acoust.,
    Speech, Signal Process., Vol. 33, Num. 4, pp 823--831, 1985

.. [4] E. D. di Claudio, R. Parisi, *WAVES: Weighted average of signal subspaces for
    robust wideband direction finding*, IEEE Trans. Signal Process., Vol. 49, Num. 10,
    2179--2191, 2001

.. [5] Y. Yeo-Sun, L. M. Kaplan, J. H. McClellan, *TOPS: New DOA estimator for wideband
    signals*, IEEE Trans. Signal Process., Vol. 54, Num. 6, pp 1977--1989, 2006

.. [6] H. Pan, R. Scheibler, E. Bezzam, I. Dokmanić, and M. Vetterli, *FRIDA:
    FRI-based DOA estimation for arbitrary array layouts*, Proc. ICASSP,
    pp 3186-3190, 2017

In this example, we generate some random signal for a source in the far field
and then simulate propagation in an anechoic 3D scene with additive white noise.

Then we perform DOA estimation and compare the errors for different algorithms.
"""

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.doa import circ_dist

# Location of original source
azimuth = 61.0 / 180.0 * np.pi  # 61 degrees
distance = 3.0  # 3 meters
room_dim = np.r_[10.0, 10.0, 3.0]

# Use AnechoicGeometry or ShoeBoxGeometry with ISMConfig(max_order=0); both are equivalent for direct-path simulation
use_anechoic_geometry = True

print(f"============ Using anechoic: {use_anechoic_geometry} ==================")

# Algorithm parameters
SNR = 0.0  # signal-to-noise ratio
c = 343.0  # speed of sound
fs = 16000  # sampling frequency
nfft = 256  # FFT size
freq_bins = np.arange(5, 60)  # FFT bins to use for estimation

# Noise variance corresponding to SNR at distance
sigma2 = 10 ** (-SNR / 10) / (4.0 * np.pi * distance) ** 2

# Create anechoic geometry
if use_anechoic_geometry:
    geom = pra.AnechoicGeometry()
    ism_cfg = pra.ISMConfig(max_order=0)
else:
    geom = pra.ShoeBoxGeometry(room_dim)
    ism_cfg = pra.ISMConfig(max_order=0)

# Source in the horizontal plane of the array
source_location = room_dim / 2 + distance * np.r_[np.cos(azimuth), np.sin(azimuth), 0.0]
rng = np.random.default_rng(0)
source_signal = rng.standard_normal((nfft // 2 + 1) * nfft)

# Circular array with radius 15 cm and 12 microphones
R_2d = pra.circular_2D_array(room_dim[:2] / 2, 12, 0.0, 0.15)
mic_positions = np.column_stack((R_2d.T, np.full(R_2d.shape[1], room_dim[2] / 2)))

# Compute RIRs and render noisy microphone signals
result = pra.compute_rir(
    geom,
    fs=fs,
    sources=source_location,
    mics=mic_positions,
    medium=pra.Medium(c=c),
    ism=ism_cfg,
)
mic_signals = result.render(
    [source_signal],
    noise=pra.WhiteNoise(rms=np.sqrt(sigma2)),
    seed=0,
)

# Compute the STFT frames needed
X = np.array(
    [pra.transform.stft.analysis(sig, nfft, nfft // 2).T for sig in mic_signals]
)

# Test all available DOA algorithms
algo_names = sorted(pra.doa.algorithms.keys())

for algo_name in algo_names:
    # max_four is used by FRIDA
    doa = pra.doa.algorithms[algo_name](R_2d, fs, nfft, c=c, max_four=4)
    doa.locate_sources(X, freq_bins=freq_bins)

    doa.polar_plt_dirac()
    plt.title(algo_name)

    print(algo_name)
    print("  Recovered azimuth:", doa.azimuth_recon / np.pi * 180.0, "degrees")
    print("  Error:", circ_dist(azimuth, doa.azimuth_recon) / np.pi * 180.0, "degrees")

plt.show()
