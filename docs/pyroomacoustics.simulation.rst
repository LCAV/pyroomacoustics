Stateless 3D Room Acoustics Simulation
======================================

.. automodule:: pyroomacoustics.simulation

The ``pyroomacoustics.simulation`` sub-package provides the stateless,
thread-safe 3D room acoustics simulation API (all primary public classes and
functions are also re-exported at top-level ``pyroomacoustics``).

It separates simulation into independent, immutable pieces:

* **Geometry** (:py:class:`~pyroomacoustics.simulation.geometry.RoomGeometry`,
  :py:class:`~pyroomacoustics.simulation.geometry.ShoeBoxGeometry`,
  :py:class:`~pyroomacoustics.simulation.geometry.AnechoicGeometry`) and mesh
  validation (:py:mod:`pyroomacoustics.simulation.validation`)
* **Acoustic medium** (:py:class:`~pyroomacoustics.simulation.medium.Medium`)
* **Transducers & Trajectories**
  (:py:class:`~pyroomacoustics.simulation.transducers.Source`,
  :py:class:`~pyroomacoustics.simulation.transducers.Microphone`,
  :py:class:`~pyroomacoustics.simulation.trajectory.Trajectory`) using
  canonical row-major ``(N, 3)`` coordinates
* **Solver configuration**
  (:py:class:`~pyroomacoustics.simulation.config.ISMConfig`,
  :py:class:`~pyroomacoustics.simulation.config.RayTracingConfig`,
  :py:class:`~pyroomacoustics.simulation.config.RIRConfig`,
  :py:class:`~pyroomacoustics.simulation.config.DynamicConfig`) with explicit
  defaults (zero reads from global ``pyroomacoustics.constants`` or
  ``pyroomacoustics.random``)
* **Simulation** (:py:class:`~pyroomacoustics.simulation.simulator.Simulator`,
  :py:func:`~pyroomacoustics.simulation.simulator.compute_rir`, and
  :py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`)
* **Results & Rendering**
  (:py:class:`~pyroomacoustics.simulation.result.RIRResult`,
  :py:class:`~pyroomacoustics.simulation.dynamic.DynamicResult`,
  :py:class:`~pyroomacoustics.simulation.result.RenderResult`,
  :py:class:`~pyroomacoustics.simulation.result.ISMPaths`,
  :py:class:`~pyroomacoustics.simulation.result.ReflectionPath`)
* **Background noise & SNR utilities** (:py:mod:`pyroomacoustics.simulation.noise`)
* **Visualization** (:py:func:`~pyroomacoustics.simulation.plotting.plot_scene`,
  :py:func:`~pyroomacoustics.simulation.plotting.plot_rir`)

Quickstart
----------

For one-off simulations, use :py:func:`~pyroomacoustics.simulation.simulator.compute_rir`
to compute RIRs and :py:meth:`~pyroomacoustics.simulation.result.RIRResult.render`
to convolve source waveforms and optionally add background noise:

.. code-block:: python

    import numpy as np
    import pyroomacoustics as pra

    rt60_tgt = 0.4
    room_dim = [8.0, 6.0, 3.0]
    e_absorption, max_order = pra.inverse_sabine(rt60_tgt, room_dim)

    geom = pra.ShoeBoxGeometry(room_dim, materials=pra.Material(e_absorption))

    # Row-major (N, 3) coordinates (or Source / Microphone instances with directivities)
    sources = [[2.0, 2.0, 1.5]]
    mics = [
        [6.0, 3.9, 1.2],
        [6.0, 4.1, 1.2],
    ]

    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=sources,
        mics=mics,
        ism=pra.ISMConfig(max_order=max_order),
    )

    # result.rirs has shape (n_mics, n_sources, n_samples); lengths are in result.lengths
    audio = np.random.randn(16000)
    mix = result.render(
        [audio],
        delays=[0.1],
        noise=pra.WhiteNoise(snr=20.0),
        seed=42,
    )

Reusing a Compiled Simulator
----------------------------

For datasets, parameter sweeps, or concurrent evaluation, construct a
:py:class:`~pyroomacoustics.simulation.simulator.Simulator` once so the C++
geometry and BVH are compiled once and reused safely across threads:

.. code-block:: python

    geom = pra.ShoeBoxGeometry(
        [9.0, 7.5, 3.5],
        materials=pra.Material(energy_absorption=0.2, scattering=0.15),
    )
    sim = pra.Simulator(
        geom,
        fs=16000,
        medium=pra.Medium(temperature=20.0, humidity=50.0, air_absorption=True),
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(n_rays=20000, receiver_radius=0.5),
    )

    # Thread-safe, deterministic per-call seeding
    res1 = sim.compute_rir(sources=[2.0, 2.0, 1.5], mics=[[6.0, 4.0, 1.2]], seed=0)
    res2 = sim.compute_rir(sources=[3.0, 2.5, 1.5], mics=[[6.0, 4.0, 1.2]], seed=1)

Custom Mixing and Noise Models
------------------------------

Propagation, mixing, and noise generation are decoupled on
:py:class:`~pyroomacoustics.simulation.result.RIRResult`:

* :py:meth:`~pyroomacoustics.simulation.result.RIRResult.convolve` returns the
  per-source propagated signals ``premix`` of shape
  ``(n_sources, n_mics, n_samples)`` without mixing or rescaling.
* :py:meth:`~pyroomacoustics.simulation.result.RIRResult.render` sums the
  propagated sources and optionally adds one or more
  :py:class:`~pyroomacoustics.simulation.noise.Noise` models
  (:py:class:`~pyroomacoustics.simulation.noise.WhiteNoise`,
  :py:class:`~pyroomacoustics.simulation.noise.ColoredNoise`,
  :py:class:`~pyroomacoustics.simulation.noise.DiffuseNoise`). Pass
  ``return_details=True`` to receive a
  :py:class:`~pyroomacoustics.simulation.result.RenderResult` containing
  ``mix``, ``clean_mix``, ``premix``, and ``noise``.
* :py:meth:`~pyroomacoustics.simulation.result.RIRResult.generate_noise` and
  :py:meth:`~pyroomacoustics.simulation.result.RIRResult.add_noise` allow
  applying noise models to any custom-mixed microphone signal.

.. code-block:: python

    # Example: custom source weighting + spherical diffuse noise at 15 dB SNR
    premix = result.convolve([src1, src2], delays=[0.0, 0.25])
    clean_mix = premix[0] + 0.5 * premix[1]
    noisy_mix = result.add_noise(
        clean_mix,
        pra.DiffuseNoise(snr=15.0, field="spherical"),
        seed=7,
    )

Mesh Rooms, Geometry Validation, and ISM Paths
----------------------------------------------

General 3D polyhedral rooms can be built from extruded 2D floor plans
(:py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.from_floorplan`) or
triangular meshes
(:py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.from_mesh`).
By default (``validate=True``), ``RoomGeometry`` verifies that the room is
closed/watertight, non-degenerate, positive-volume, and has outward-pointing
wall normals. Pass ``auto_orient=True`` to ``from_mesh`` (or call
:py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.oriented`) to
automatically fix inconsistent or inward-pointing face winding.

To inspect specular reflection paths after running ISM, pass
``return_paths=True`` to ``compute_rir`` and query
:py:class:`~pyroomacoustics.simulation.result.ISMPaths`:

.. code-block:: python

    res = sim.compute_rir(sources=[2.0, 2.0, 1.5], mics=[[6.0, 4.0, 1.2]], return_paths=True)
    paths = res.ism_paths[0].reconstruct_paths(mic=0, max_order=2)

Moving Sources and Receivers (Dynamic Auralization)
---------------------------------------------------

To simulate moving or rotating sources and microphones, attach a
:py:class:`~pyroomacoustics.simulation.trajectory.Trajectory` to any
:py:class:`~pyroomacoustics.simulation.transducers.Source` or
:py:class:`~pyroomacoustics.simulation.transducers.Microphone` (static and
moving transducers can be freely mixed) and call
:py:meth:`~pyroomacoustics.simulation.simulator.Simulator.compute_dynamic` (or
the functional shortcut
:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`).

The dynamic backend combines three physically exact stages:

* **Direct sound & early specular ISM (C++ Variable Delay Line)**: solves
  retarded emission times :math:`t_e = t - d(t_e)/c`, tracks BVH visibility
  with raised-cosine occlusion gating across non-convex rooms, and renders
  continuous fractional delays via a multi-threaded C++ Kaiser-windowed sinc
  VDL for exact Doppler shifts and zero spatial-aliasing grid artifacts.
* **Measured directivities & SOFA HRTFs (minimum-phase + fractional ITD)**:
  :py:class:`~pyroomacoustics.directivities.MeasuredDirectivity` instances are
  lazily factored into minimum-phase filters and smooth fractional onset
  delays with spherical Delaunay barycentric interpolation. Routing onset
  delays into the VDL and crossfading phase-aligned minimum-phase filters
  eliminates comb-filter notches during fast head or source motion.
* **Late diffuse reverberation (coarse-anchor dynamic RT)**: selects coarse
  spatial/angular RT anchors (configured via
  :py:class:`~pyroomacoustics.simulation.config.DynamicConfig`), holds poses
  causally across stationary intervals, and blends diffuse tails using
  equal-power (:math:`\cos/\sin`) output crossfading. Enable at least
  ``ISMConfig(max_order=0)`` whenever coherent moving direct-sound propagation
  and Doppler are needed.

.. code-block:: python

    import numpy as np
    import pyroomacoustics as pra

    # Moving source flying past a stationary stereo pair in a 3D shoebox room
    geom = pra.ShoeBoxGeometry(
        [8.0, 6.0, 3.2],
        materials=pra.Material(energy_absorption=0.25, scattering=0.2),
    )
    traj_src = pra.Trajectory.linear(
        start=[1.5, 1.5, 1.5], end=[6.5, 1.5, 1.5], duration=1.5
    )
    sim = pra.Simulator(
        geom,
        fs=44100,
        ism=pra.ISMConfig(max_order=2),
        rt=pra.RayTracingConfig(n_rays=20000, receiver_radius=0.5),
        dynamic=pra.DynamicConfig(update_rate=200.0, rt_max_dist=0.5),
    )
    dyn = sim.compute_dynamic(
        sources=pra.Source(traj_src),
        mics=[[4.0, 3.9, 1.5], [4.0, 4.1, 1.5]],
        seed=42,
    )

    # Render any dry source waveform through the precomputed dynamic scene
    t = np.arange(int(1.5 * 44100)) / 44100.0
    dry = np.sin(2.0 * np.pi * 1000.0 * t)
    mix = dyn.render(dry)  # shape (2, n_samples)

See ``examples/dynamic_moving_source.py`` and
``examples/directivities/dynamic_binaural_moving_head.py`` for complete
runnable scripts (including moving/rotating SOFA HRTF binaural rendering).

Migrating from Legacy ``Room`` / ``ShoeBox``
--------------------------------------------

The stateful :py:class:`~pyroomacoustics.room.Room`,
:py:class:`~pyroomacoustics.room.ShoeBox`, and
:py:class:`~pyroomacoustics.room.AnechoicRoom` classes remain supported for 3D
rooms (and provide :py:meth:`~pyroomacoustics.room.Room.to_geometry`,
:py:meth:`~pyroomacoustics.room.Room.to_simulator`, and
:py:meth:`~pyroomacoustics.room.Room.to_rir_result` bridges). Key differences
when moving to the stateless API:

* **Row-major coordinates**: use ``(N, 3)`` instead of column-major
  ``(3, N)``. When using 2D array helpers like ``circular_2D_array``, transpose
  and append a ``z`` coordinate (or stack to shape ``(N, 3)``).
* **Audio signals and delays are decoupled from sources** and passed to
  ``result.render(signals, delays=...)`` or ``result.convolve(signals, delays=...)``.
* **No global state**: pass ``Medium(...)``, ``RIRConfig(...)``,
  ``num_threads=...``, and ``seed=...`` explicitly rather than mutating
  ``pra.constants`` or ``pra.random.seed(...)``.
* **2D room simulation has been removed**: extrude 2D floorplans with
  :py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.from_floorplan`
  (or ``Room.from_corners(...).extrude(height)``) and use
  ``plot_scene(..., view="top")`` for 2D top-down plots.

Submodules
----------

.. toctree::
   :maxdepth: 4

   pyroomacoustics.simulation.geometry
   pyroomacoustics.simulation.validation
   pyroomacoustics.simulation.medium
   pyroomacoustics.simulation.transducers
   pyroomacoustics.simulation.trajectory
   pyroomacoustics.simulation.config
   pyroomacoustics.simulation.simulator
   pyroomacoustics.simulation.result
   pyroomacoustics.simulation.dynamic
   pyroomacoustics.simulation.noise
   pyroomacoustics.simulation.plotting
   pyroomacoustics.simulation.ism
   pyroomacoustics.simulation.rt
