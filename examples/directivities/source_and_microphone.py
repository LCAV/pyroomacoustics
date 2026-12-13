import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.directivities import DirectionVector, FigureEight, HyperCardioid

shoebox = True
energy_absorption = 0.4
source_pos = [2, 1.8, 1.8]
mic_pos = [3.5, 1.8, 1.0]
colatitude = 90


# make 3D room
if shoebox:
    room = pra.ShoeBox(
        p=[5, 3, 3],
        materials=pra.Material(energy_absorption),
        fs=16000,
        max_order=40,
    )
else:
    corners = np.array([[0, 0], [0, 3], [5, 3], [5, 1], [3, 1], [3, 0]]).T
    room = pra.Room.from_corners(
        corners, materials=pra.Material(energy_absorption), max_order=10, fs=16000
    )
    room.extrude(3)

# add source with directivity
source_dir = FigureEight(
    orientation=DirectionVector(azimuth=90, colatitude=colatitude, degrees=True),
)
room.add_source(position=source_pos, directivity=source_dir)

# add microphone with directivity
mic_dir = HyperCardioid(
    orientation=DirectionVector(azimuth=0, colatitude=colatitude, degrees=True),
)
room.add_microphone(loc=mic_pos, directivity=mic_dir)

# plot room
fig, ax = room.plot()
ax.set_xlim([-1, 6])
ax.set_ylim([-1, 4])
ax.set_zlim([-1, 4])

# plot RIR
room.plot_rir()
plt.show()
