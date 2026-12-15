"""
This script demonstrates and compares the different simulators:

- Image Source Method (ISM) order 17
- Ray Tracing (RT) only
- Hybrid ISM/RT with ISM order 17
- Hybrid ISM/RT with ISM order 3

It compares the theoretical and measured RT60 and the computation times.

We can observe that order 17 is not sufficient when using only the ISM.
RT is able to simulate the whole tail.
Also, the RT60 of ISM is not completely consistent with the Hybrid method as it
doesn't include scattering. Scattering reduces the length of the reverberant tail.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import pyroomacoustics as pra

# Room dimensions and wall materials
room_dim = [10.67, 7.5, 3.5]
materials = pra.make_materials(
    ceiling=(0.25, 0.01),
    floor=(0.5, 0.1),
    east=(0.15, 0.15),
    west=(0.07, 0.15),
    north=(0.15, 0.15),
    south=(0.10, 0.15),
)

fs = 16000
geom = pra.ShoeBoxGeometry(room_dim, materials=materials)
medium = pra.Medium(air_absorption=True)
source = [2.5, 7.1, 2.0]
mic = [2.0, 1.5, 2.0]

configs = {
    "ISM17": (pra.ISMConfig(max_order=17), None),
    "RT_only": (None, pra.RayTracingConfig()),
    "Hybrid17": (pra.ISMConfig(max_order=17), pra.RayTracingConfig()),
    "Hybrid3": (pra.ISMConfig(max_order=3), pra.RayTracingConfig()),
}


if __name__ == "__main__":
    rt60_sabine = geom.rt60_theory(medium=medium, fs=fs, formula="sabine")
    rt60_eyring = geom.rt60_theory(medium=medium, fs=fs, formula="eyring")

    for name, (ism_cfg, rt_cfg) in configs.items():
        print("Simulate:", name)

        sim = pra.Simulator(
            geom,
            fs=fs,
            medium=medium,
            ism=ism_cfg,
            rt=rt_cfg,
        )

        t0 = time.perf_counter()
        result = sim.compute_rir(sources=source, mics=mic, seed=0)
        elapsed = time.perf_counter() - t0

        rir = result.rirs[0, 0, : result.lengths[0, 0]]
        time_vec = np.arange(rir.shape[0]) / fs

        plt.figure(1)
        plt.plot(time_vec, rir, label=name)
        plt.legend()

        plt.figure(2)
        rt60 = result.measure_rt60(
            plot=True, decay_db=30.0, label=name, linear_domain_fit=True
        )

        print("  RT60:")
        print(f"    - Eyring   {rt60_eyring:.3f} s")
        print(f"    - Sabine   {rt60_sabine:.3f} s")
        print(f"    - Measured {rt60[0, 0]:.3f} s")
        print(f"  Computation time: {elapsed:.6f} s\n")

    plt.show()
