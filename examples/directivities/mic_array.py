import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.directivities import DirectionVector, HyperCardioid

orientation = DirectionVector(azimuth=0, colatitude=0, degrees=True)

# Create room geometry
geom = pra.ShoeBoxGeometry([7.0, 7.0, 3.0], materials=pra.Material(0.4))

# Source location
source = [1.0, 1.0, 1.7]

# Linear microphone array with shared directivity (row-major (M, 3))
M = 3
R_2d = pra.linear_2D_array(center=[5, 5], M=M, phi=0, d=0.7)
mic_positions = np.column_stack((R_2d.T, np.ones(M)))
directivity = HyperCardioid(orientation=orientation)
mics = [pra.Microphone(pos, directivity=directivity) for pos in mic_positions]

# Compute RIR
result = pra.compute_rir(
    geom,
    fs=16000,
    sources=source,
    mics=mics,
    ism=pra.ISMConfig(max_order=40),
)

# Plot room and RIRs
fig, ax = pra.plot_scene(geom, sources=source, mics=mics)
ax.set_xlim([-1, 8])
ax.set_ylim([-1, 8])
ax.set_zlim([-1, 4])

pra.plot_rir(result)
plt.show()
