"""
This sample program demonstrate how to import a model from an STL file.
Currently, the materials need to be set in the program which is not very practical
when different walls have different materials.

The STL file was kindly provided by Diego Di Carlo (@Chutlhu).
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits import mplot3d

import pyroomacoustics as pra

try:
    from stl import mesh
except ImportError as err:
    print(
        "The numpy-stl package is required for this example. "
        "Install it with `pip install numpy-stl`"
    )
    raise err

default_stl_path = Path(__file__).parent / "data/INRIA_MUSIS.stl"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basic room from STL file example")
    parser.add_argument(
        "--file", type=str, default=default_stl_path, help="Path to STL file"
    )
    args = parser.parse_args()

    material = pra.Material(energy_absorption=0.2, scattering=0.1)

    # with numpy-stl
    the_mesh = mesh.Mesh.from_file(args.file)
    ntriang = the_mesh.vectors.shape[0]
    size_reduc_factor = 500.0  # to get a realistic room size (not 3km)

    # numpy-stl stores one (3, 3) vertex array per triangle; flatten into
    # (vertices, faces) for Room.from_mesh
    vertices = the_mesh.vectors.reshape(-1, 3) / size_reduc_factor
    faces = np.arange(ntriang * 3, dtype=np.int32).reshape(ntriang, 3)

    room = (
        pra.Room.from_mesh(
            vertices=vertices,
            faces=faces,
            materials=material,
            fs=16000,
            max_order=3,
            ray_tracing=True,
            air_absorption=True,
        )
        .add_source([-2.0, 2.0, 1.8])
        .add_microphone_array(np.c_[[-6.5, 8.5, 3 + 0.1], [-6.5, 8.1, 3 + 0.1]])
    )

    # compute the rir
    room.image_source_model()
    room.ray_tracing()
    room.compute_rir()
    room.plot_rir()

    # show the room
    room.plot(img_order=1)
    plt.show()
