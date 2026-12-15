"""
This example shows how to create a delay-and-sum beamformer in an anechoic 3D scene.
"""

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra

fs = 8000
geom = pra.AnechoicGeometry()

# Source position in 3D
source_pos = [2.5, 4.5, 1.5]

# Linear microphone array with 4 microphones, angle 0 deg, spacing 4 cm at z = 1.5 m
R = pra.linear_2D_array([2.0, 1.5], 4, 0.0, 0.04)
R = np.vstack((R, np.full((1, R.shape[1]), 1.5)))
mics = pra.Beamformer(R, fs)

# Compute delay-and-sum weights targeting the direct source
mics.rake_delay_and_sum_weights(pra.SoundSource(source_pos))

# Plot the scene and microphone array
pra.plot_scene(geom, sources=source_pos, mics=R.T)
plt.show()
