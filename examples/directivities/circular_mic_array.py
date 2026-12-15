import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra
from pyroomacoustics.directivities import Cardioid, DirectionVector

mic_rotation = 0.0
room_dim = [7.0, 7.0, 5.0]
source_loc = [5.0, 2.5, 4.0]
center = [3.0, 3.0, 2.0]
colatitude = 90.0
M = 7
radius = 0.5

# Make a 3D shoebox room geometry
geom = pra.ShoeBoxGeometry(room_dim)

# Build a circular microphone array in the xy-plane with cardioid mics facing outward
R_2d = pra.circular_2D_array(
    center=center[:2], M=M, phi0=np.deg2rad(mic_rotation), radius=radius
)
mic_positions = np.column_stack((R_2d.T, np.full(M, center[2])))
azimuths = mic_rotation + np.arange(M) * (360.0 / M)
mics = [
    pra.Microphone(
        pos,
        directivity=Cardioid(
            orientation=DirectionVector(azimuth=az, colatitude=colatitude, degrees=True)
        ),
    )
    for pos, az in zip(mic_positions, azimuths)
]

# Plot everything
fig, ax = pra.plot_scene(geom, sources=source_loc, mics=mics)
ax.set_xlim([-1, 8])
ax.set_ylim([-1, 8])
ax.set_zlim([-1, 6])

plt.show()
