"""
In this example, we construct an L-shaped 3D room by extruding a 2D floor
polygon with ``RoomGeometry.from_footprint``. Then we place one source and one
microphone in the room and compute the room impulse response using the hybrid
ISM/RT simulator.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

import pyroomacoustics as pra

# Create the 3D L-shaped room by extruding a row-major (N, 2) floor polygon
footprint = np.array([[0, 0], [0, 10], [7.5, 10], [7.5, 6], [5, 6], [5, 0]])
mat = pra.Material(0.15, 0.1)
geom = pra.RoomGeometry.from_footprint(footprint, height=10.0, materials=mat)

# Source and microphone locations in 3D
fs, audio_anechoic = wavfile.read("examples/input_samples/cmu_arctic_us_aew_a0001.wav")
source = [1.5, 1.7, 1.6]
mic = [3.0, 2.25, 0.6]

# Compute the RIR using the hybrid ISM + ray-tracing simulator
t0 = time.perf_counter()
result = pra.compute_rir(
    geom,
    fs=fs,
    sources=source,
    mics=mic,
    medium=pra.Medium(air_absorption=True),
    ism=pra.ISMConfig(max_order=3),
    rt=pra.RayTracingConfig(receiver_radius=0.5),
    seed=0,
)
rt60 = result.measure_rt60()[0, 0]
print("Done in", time.perf_counter() - t0, "seconds.")
print("RT60:", rt60)

pra.plot_rir(result)
plt.show()

mic_signals = result.render([audio_anechoic])
wavfile.write(
    "aaa.wav",
    fs,
    pra.normalize(mic_signals[0], bits=16).astype(np.int16),
)
