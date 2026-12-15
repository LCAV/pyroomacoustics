"""
This example creates a room with reverberation time specified by inverting Sabine's formula.
This results in a reverberation time slightly longer than desired.
The audio sample with the reverb added is saved back to `examples/samples/guitar_16k_reverb_<method>.wav`.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

import pyroomacoustics as pra

methods = ["ism", "hybrid"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simulates and adds reverberation to a dry sound sample. Saves it into `./examples/samples`."
    )
    parser.add_argument(
        "--method",
        "-m",
        choices=methods,
        default=methods[0],
        help="Simulation method to use",
    )
    args = parser.parse_args()

    # The desired reverberation time and dimensions of the room
    rt60_tgt = 0.3  # seconds
    room_dim = [10.0, 7.5, 3.5]  # meters

    # Import a mono wavfile as the source signal
    fs, audio = wavfile.read("examples/samples/guitar_16k.wav")

    # Invert Sabine's formula to obtain the parameters for the ISM simulator
    e_absorption, max_order = pra.inverse_sabine(rt60_tgt, room_dim)

    # Define the 3D shoebox geometry and acoustic medium
    geom = pra.ShoeBoxGeometry(room_dim, materials=pra.Material(e_absorption))
    medium = pra.Medium(air_absorption=True)

    # Configure ISM-only or hybrid ISM/ray-tracing simulation
    if args.method == "ism":
        ism_cfg = pra.ISMConfig(max_order=max_order, use_rand_ism=True)
        rt_cfg = None
    else:
        ism_cfg = pra.ISMConfig(max_order=3)
        rt_cfg = pra.RayTracingConfig()

    # Source and microphone locations in row-major (N, 3) coordinates
    sources = [
        [2.5, 3.73, 1.76],
        [2.5, 4.73, 1.76],
    ]
    mics = [
        [6.3, 4.87, 1.2],
        [6.3, 4.93, 1.2],
        [6.3, 4.98, 1.2],
    ]

    # Compute the room impulse responses
    result = pra.compute_rir(
        geom,
        fs=fs,
        sources=sources,
        mics=mics,
        medium=medium,
        ism=ism_cfg,
        rt=rt_cfg,
        seed=0,
    )

    # Render the microphone signals with 0.5 s onset delay for each source
    mic_signals = result.render([audio, audio], delays=[0.5, 0.5])

    wavfile.write(
        f"examples/samples/guitar_16k_reverb_{args.method}.wav",
        fs,
        pra.normalize(mic_signals, bits=16).astype(np.int16).T,
    )

    # Measure the reverberation time
    rt60 = result.measure_rt60()
    print(f"The desired RT60 was {rt60_tgt}")
    print(f"The measured RT60 is {rt60[1, 0]}")

    # Plot the RIRs
    select = None  # plot all RIRs
    # select = (2, 0)  # uncomment to only plot the RIR from mic 2 -> src 0
    # select = [(0, 0), (2, 0)]  # only mic 0 -> src 0, mic 2 -> src 0
    pra.plot_rir(result, select=select, kind="ir")  # impulse responses
    pra.plot_rir(result, select=select, kind="tf")  # transfer function
    pra.plot_rir(result, select=select, kind="spec")  # spectrograms

    plt.tight_layout()
    plt.show()
