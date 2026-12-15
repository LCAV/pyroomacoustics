"""
This example creates a free-field simulation of direction of arrival estimation.
"""

import argparse

import numpy as np

import pyroomacoustics as pra

methods = ["MUSIC", "FRIDA", "WAVES", "TOPS", "CSSM", "SRP", "NormMUSIC"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Estimates the direction of arrival of a sound source."
    )
    parser.add_argument(
        "--method",
        "-m",
        choices=methods,
        default=methods[0],
        help="DOA method to use",
    )
    args = parser.parse_args()

    # White noise signal for the source
    nfft = 256
    fs = 16000
    rng = np.random.default_rng(0)
    x = rng.standard_normal((nfft // 2 + 1) * nfft)

    # Free-field (anechoic) geometry
    geom = pra.AnechoicGeometry()

    # Source at 90 degrees azimuth and 5 meters from origin
    azimuth_true = np.pi / 2
    source = [5.0 * np.cos(azimuth_true), 5.0 * np.sin(azimuth_true), 0.0]

    # Microphone array in row-major (M, 3) coordinates
    mic_locs = np.array(
        [
            [0.1, 0.1, 0.0],
            [-0.1, 0.1, 0.0],
            [-0.1, -0.1, 0.0],
            [0.1, -0.1, 0.0],
        ]
    )

    # Compute anechoic RIRs and render microphone signals
    result = pra.compute_rir(geom, fs=fs, sources=source, mics=mic_locs)
    mic_signals = result.render([x])

    # Frequency-domain input for DOA algorithms
    X = pra.transform.stft.analysis(
        mic_signals.T, nfft, nfft // 2, win=np.hanning(nfft)
    )
    X = np.swapaxes(X, 2, 0)

    # Perform DOA estimation (DOA expects (dim, n_mics) array layout)
    doa = pra.doa.algorithms[args.method](mic_locs.T, fs, nfft)
    doa.locate_sources(X)

    # Evaluate result
    print("Source is estimated at:", doa.azimuth_recon)
    print("Real source is at:", azimuth_true)
    print("Error:", pra.doa.circ_dist(azimuth_true, doa.azimuth_recon))
