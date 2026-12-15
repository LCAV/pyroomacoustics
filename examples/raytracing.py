"""
This example program demonstrates the use of ray tracing
for the simulation of rooms of different sizes.
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra

reverb_opts = {
    "medium": {"e_abs": 0.3},
    "short": {"e_abs": 0.7},
    "long": {"e_abs": 0.1},
}

size_opts = {
    "medium": {"mult": 2.5, "receiver_radius": 0.2},
    "large": {"mult": 5.0, "receiver_radius": 0.5},
    "small": {"mult": 1.0, "receiver_radius": 0.1},
}


def get_rir(size, reverb):
    mult = size_opts[size]["mult"]
    footprint = mult * np.array([[0, 0], [0, 4], [3, 2], [3, 0]])
    mat = pra.Material(reverb_opts[reverb]["e_abs"])

    geom = pra.RoomGeometry.from_footprint(
        footprint,
        height=mult * 2.5,
        materials=mat,
    )

    source = mult * np.array([1.8, 0.4, 1.6])
    mic = mult * np.array([0.5, 1.2, 0.5])

    t0 = time.perf_counter()
    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=source,
        mics=mic,
        ism=pra.ISMConfig(max_order=2),
        rt=pra.RayTracingConfig(receiver_radius=size_opts[size]["receiver_radius"]),
        seed=0,
    )
    print("Computation time:", time.perf_counter() - t0)

    return result, geom, source, mic


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Demonstrates the use of ray tracing for rooms of "
            "different size and reverberation time"
        )
    )
    size_choices = list(size_opts.keys())
    reverb_choices = list(reverb_opts.keys())
    parser.add_argument(
        "size",
        nargs="?",
        choices=size_choices,
        default=size_choices[0],
        help="room size",
    )
    parser.add_argument(
        "reverb",
        nargs="?",
        choices=reverb_choices,
        default=reverb_choices[0],
        help="amount of reverberation",
    )
    args = parser.parse_args()

    result, geom, source, mic = get_rir(size=args.size, reverb=args.reverb)

    pra.plot_scene(geom, sources=source, mics=mic)
    plt.title("The room we have simulated")

    pra.plot_rir(result)
    plt.show()
