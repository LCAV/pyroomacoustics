import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.directivities import DirectionVector, FigureEight, HyperCardioid

shoebox = True
energy_absorption = 0.4
source_pos = [2.0, 1.8, 1.8]
mic_pos = [3.5, 1.8, 1.0]
colatitude = 90

# Make 3D room geometry
if shoebox:
    geom = pra.ShoeBoxGeometry(
        [5.0, 3.0, 3.0], materials=pra.Material(energy_absorption)
    )
    max_order = 40
else:
    footprint = np.array([[0, 0], [0, 3], [5, 3], [5, 1], [3, 1], [3, 0]])
    geom = pra.RoomGeometry.from_footprint(
        footprint, height=3.0, materials=pra.Material(energy_absorption)
    )
    max_order = 10

# Source and microphone with directivities
source_dir = FigureEight(
    orientation=DirectionVector(azimuth=90, colatitude=colatitude, degrees=True),
)
source = pra.Source(position=source_pos, directivity=source_dir)

mic_dir = HyperCardioid(
    orientation=DirectionVector(azimuth=0, colatitude=colatitude, degrees=True),
)
mic = pra.Microphone(position=mic_pos, directivity=mic_dir)

# Compute RIR
result = pra.compute_rir(
    geom,
    fs=16000,
    sources=source,
    mics=mic,
    ism=pra.ISMConfig(max_order=max_order),
)

# Plot room and directivities
fig, ax = pra.plot_scene(geom, sources=source, mics=mic)
ax.set_xlim([-1, 6])
ax.set_ylim([-1, 4])
ax.set_zlim([-1, 4])

# Plot RIR
pra.plot_rir(result)
plt.show()
