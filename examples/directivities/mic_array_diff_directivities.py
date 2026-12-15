import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.directivities import Cardioid, DirectionVector, HyperCardioid

dir_1 = Cardioid(
    orientation=DirectionVector(azimuth=180, colatitude=30, degrees=True),
)
dir_2 = HyperCardioid(
    orientation=DirectionVector(azimuth=0, colatitude=30, degrees=True),
)
# source_dir = None
source_dir = HyperCardioid(
    orientation=DirectionVector(azimuth=45, colatitude=90, degrees=True),
)

# Create room geometry
geom = pra.ShoeBoxGeometry([7.0, 7.0, 3.0], materials=pra.Material(0.4))

# Source with directivity
source = pra.Source([1.0, 1.0, 1.7], directivity=source_dir)

# Linear microphone array with per-microphone directivities
M = 2
R_2d = pra.linear_2D_array(center=[5, 5], M=M, phi=0, d=0.7)
mic_positions = np.column_stack((R_2d.T, np.ones(M)))
mics = [
    pra.Microphone(pos, directivity=d) for pos, d in zip(mic_positions, [dir_1, dir_2])
]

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
