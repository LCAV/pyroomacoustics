"""
This example demonstrates how to build a 3D polygonal room for multi-band
simulation with per-wall frequency-dependent materials.

2022 (c) @noahdeetzers, @fakufaku
"""

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra

# Define frequency-dependent materials
ceiling_mat = pra.Material(
    {
        "description": "Example ceiling material",
        "coeffs": [0.1, 0.2, 0.1, 0.1, 0.1, 0.05],
        "center_freqs": [125, 250, 500, 1000, 2000, 4000],
    }
)
floor_mat = pra.Material(
    {
        "description": "Example floor material",
        "coeffs": [0.1, 0.2, 0.1, 0.1, 0.1, 0.05],
        "center_freqs": [125, 250, 500, 1000, 2000, 4000],
    }
)
wall_mat = pra.Material(
    {
        "description": "Example wall material",
        "coeffs": [0.1, 0.2, 0.1, 0.1, 0.1, 0.05],
        "center_freqs": [125, 250, 500, 1000, 2000, 4000],
    }
)


def make_complex_geometry(height):
    """Create a 3D non-convex room with 9 non-orthogonal side walls."""
    footprint = 4.0 * np.array(
        [[1, 0], [0, 2], [0, 3], [1, 4], [1.5, 3.8], [2, 4], [3, 3], [3, 2], [2, 0]]
    )
    side_materials = [wall_mat] * len(footprint)

    return pra.RoomGeometry.from_footprint(
        footprint,
        height=height,
        materials=side_materials,
        floor_material=floor_mat,
        ceiling_material=ceiling_mat,
    )


if __name__ == "__main__":
    geom = make_complex_geometry(height=5.0)
    source = [3.0, 3.0, 0.5]
    mics = [
        [3.0, 2.25, 0.6],
        [2.2, 2.1, 0.55],
    ]

    result = pra.compute_rir(
        geom,
        fs=8000,
        sources=source,
        mics=mics,
        ism=pra.ISMConfig(max_order=1),
        return_paths=True,
    )

    fig, ax = pra.plot_scene(
        geom, sources=source, mics=mics, result=result, img_order=1
    )
    ax.set_xlim([0, 12])
    ax.set_ylim([0, 12])
    ax.set_zlim([0, 12])
    plt.show()
