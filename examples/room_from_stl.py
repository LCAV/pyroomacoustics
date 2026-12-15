"""
This sample program demonstrates how to import a 3D room model from an STL file
using ``RoomGeometry.from_mesh`` and simulate it with the hybrid ISM/RT engine.

The STL file was kindly provided by Diego Di Carlo (@Chutlhu).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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

    # Load triangles with numpy-stl and flatten into (vertices, faces)
    the_mesh = mesh.Mesh.from_file(args.file)
    ntriang = the_mesh.vectors.shape[0]
    size_reduc_factor = 500.0  # scale to realistic room dimensions (meters)

    vertices = the_mesh.vectors.reshape(-1, 3) / size_reduc_factor
    faces = np.arange(ntriang * 3, dtype=np.int32).reshape(ntriang, 3)

    geom = pra.RoomGeometry.from_mesh(
        vertices=vertices,
        faces=faces,
        materials=material,
        auto_orient=True,
    )

    source = [-2.0, 2.0, 1.8]
    mics = [
        [-6.5, 8.5, 3.1],
        [-6.5, 8.1, 3.1],
    ]

    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=source,
        mics=mics,
        medium=pra.Medium(air_absorption=True),
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(),
        return_paths=True,
        seed=0,
    )

    pra.plot_rir(result)
    pra.plot_scene(geom, sources=source, mics=mics, result=result, img_order=1)
    plt.show()
