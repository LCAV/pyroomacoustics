Room Acoustics Simulation
=========================

Pyroomacoustics simulates how sound propagates from sources to microphones
inside a 3D acoustic environment. Two complementary acoustic models are
available and can be used individually or combined in a **hybrid** simulation:

* **Image Source Model (ISM)** [1]_: computes exact early specular reflections
  by mirroring sound sources across the room's surfaces up to a chosen
  reflection order.
* **Ray Tracing (RT)** [2]_, [3]_: launches stochastic energy rays from each
  source to capture diffuse late reverberation, rough-wall scattering, and
  arbitrary 3D room geometries.

Combining ISM for early reflections with ray tracing for the diffuse late tail
gives both accurate spatial localization and realistic reverberation decay.
Both static scenes (Room Impulse Responses) and dynamic scenes (moving and
rotating sources or microphones) share the same core building blocks.

.. note::

    For configuration details of the acoustic solvers, see
    :doc:`pyroomacoustics.parameters`. For source and microphone directional
    patterns (cardioids, spherical harmonics, and SOFA HRTFs), see
    :doc:`pyroomacoustics.directivities`. If you are maintaining older code
    written with ``Room`` or ``ShoeBox``, see
    :doc:`pyroomacoustics.room`.

Overview and Workflow
---------------------

A simulation is organized into four clean stages: describe the scene, compute
the acoustic propagation, inspect or reuse the result, and render dry audio
into microphone signals.

.. image:: img/simulation_workflow.svg
   :alt: Pyroomacoustics room acoustics simulation workflow diagram
   :align: center

Each part of a scene is represented by its own lightweight, reusable object:

* **Room Geometry & Materials**
  (:py:class:`~pyroomacoustics.simulation.geometry.ShoeBoxGeometry`,
  :py:class:`~pyroomacoustics.simulation.geometry.RoomGeometry`,
  :py:class:`~pyroomacoustics.simulation.geometry.AnechoicGeometry`,
  :py:class:`~pyroomacoustics.materials.database.Material`):
  Define the shape of the environment — a rectangular box, a room extruded from
  a 2D floor plan, a general 3D triangular mesh, or free space — along with how
  its surfaces absorb and scatter sound across frequency bands.
* **Acoustic Medium**
  (:py:class:`~pyroomacoustics.simulation.medium.Medium`):
  Describes the air inside the room, including speed of sound, temperature,
  relative humidity, and optional frequency-dependent air absorption.
* **Sources & Microphones**
  (:py:class:`~pyroomacoustics.simulation.transducers.Source`,
  :py:class:`~pyroomacoustics.simulation.transducers.Microphone`,
  :py:class:`~pyroomacoustics.simulation.trajectory.Trajectory`):
  Specify where sound sources and receivers are located, their optional
  directional patterns (such as cardioid patterns or binaural HRTFs), and
  optional 3D motion/rotation trajectories over time. Plain ``[x, y, z]``
  coordinates can also be passed directly whenever default omnidirectional,
  stationary transducers are sufficient.
* **Simulation Parameters**
  (:py:class:`~pyroomacoustics.simulation.config.ISMConfig`,
  :py:class:`~pyroomacoustics.simulation.config.RayTracingConfig`,
  :py:class:`~pyroomacoustics.simulation.config.RIRConfig`,
  :py:class:`~pyroomacoustics.simulation.config.DynamicConfig`):
  Control the acoustic solver settings such as reflection order, ray count,
  receiver detector radius, fractional-delay filtering, and dynamic update
  rate. See :doc:`pyroomacoustics.parameters` for full documentation of every
  parameter.
* **Acoustic Results & Audio Rendering**
  (:py:func:`~pyroomacoustics.simulation.simulator.compute_rir`,
  :py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`,
  :py:class:`~pyroomacoustics.simulation.simulator.Simulator`,
  :py:class:`~pyroomacoustics.simulation.result.RIRResult`,
  :py:class:`~pyroomacoustics.simulation.dynamic.DynamicResult`):
  Acoustic propagation is computed independently of any audio recording. Once
  you have an :py:class:`~pyroomacoustics.simulation.result.RIRResult` or
  :py:class:`~pyroomacoustics.simulation.dynamic.DynamicResult`, you can render
  as many dry signals, onset delays, custom mixes, and background
  :py:mod:`~pyroomacoustics.simulation.noise` conditions as you like without
  re-running the room acoustics solver.

Simulating a Shoebox Room (Quickstart)
--------------------------------------

Rectangular ("shoebox") rooms are defined by their three side lengths
``[length, width, height]`` in meters and are especially quick to set up.
In this example, we use Sabine's formula
(:py:func:`~pyroomacoustics.acoustics.inverse_sabine`) to choose a wall
absorption coefficient and ISM reflection order for a target reverberation time
(*RT60*, the time required for sound energy to decay by 60 dB):

.. code-block:: python

    import numpy as np
    import pyroomacoustics as pra
    from scipy.io import wavfile

    # 1. Define the room dimensions and desired reverberation time
    rt60_tgt = 0.4  # seconds
    room_dim = [9.0, 7.5, 3.5]  # meters
    e_absorption, max_order = pra.inverse_sabine(rt60_tgt, room_dim)

    geom = pra.ShoeBoxGeometry(
        room_dim,
        materials=pra.Material(e_absorption),
    )

    # 2. Place a source and a two-microphone array (coordinates in meters)
    sources = [[2.5, 3.73, 1.76]]
    mics = [
        [6.3, 4.87, 1.2],
        [6.3, 4.93, 1.2],
    ]

    # 3. Compute the Room Impulse Responses (RIRs)
    fs, audio = wavfile.read("examples/input_samples/cmu_arctic_us_aew_a0001.wav")
    result = pra.compute_rir(
        geom,
        fs=fs,
        sources=sources,
        mics=mics,
        ism=pra.ISMConfig(max_order=max_order),
    )

    # 4. Render the dry speech through the room (with an optional onset delay and noise)
    mic_signals = result.render(
        [audio],
        delays=[0.2],
        noise=pra.WhiteNoise(snr=20.0),
        seed=42,
    )

    # Inspect the measured RT60 and visualize the scene or RIRs
    rt60_meas = result.measure_rt60()
    print(f"Target RT60: {rt60_tgt:.2f} s | Measured RT60: {rt60_meas[0, 0]:.2f} s")

``result.rirs`` is an array of shape ``(n_mics, n_sources, n_samples)``, and
``result.lengths`` gives the exact unpadded length of each RIR. Because
``result`` only depends on the room and transducer geometry, calling
``result.render(...)`` with a different speech clip or SNR is instantaneous.

.. note::

    Sabine's formula is an analytical approximation, so the measured RT60 of a
    simulated room can differ somewhat from ``rt60_tgt``. In addition, the
    fractional-delay filter used to place continuous reflection arrival times on
    the discrete sample grid introduces a constant onset delay of
    ``rir.frac_delay_length // 2`` samples (40 samples by default; see
    :py:class:`~pyroomacoustics.simulation.config.RIRConfig`).

Hybrid ISM + Ray Tracing & Wall Scattering
------------------------------------------

For realistic rooms with frequency-dependent materials, diffuse scattering, and
long reverberation tails, enable **hybrid** simulation by providing both
``ism`` (typically ``max_order=3``) and ``rt``:

.. code-block:: python

    # Frequency-dependent wall material with 15% diffuse scattering
    wall_mat = pra.Material(
        energy_absorption={
            "coeffs": [0.10, 0.14, 0.20, 0.25, 0.30, 0.35],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000],
        },
        scattering=0.15,
    )
    geom = pra.ShoeBoxGeometry([9.0, 7.5, 3.5], materials=wall_mat)

    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=[[2.5, 3.7, 1.7]],
        mics=[[6.3, 4.9, 1.2]],
        medium=pra.Medium(temperature=20.0, humidity=50.0, air_absorption=True),
        ism=pra.ISMConfig(max_order=3, use_rand_ism=True, max_rand_disp=0.05),
        rt=pra.RayTracingConfig(n_rays=20000, receiver_radius=0.5),
        seed=0,
    )

* **Early specular reflections (ISM)**: captures exact reflection timings and
  directions up to ``max_order``. Setting ``use_rand_ism=True`` adds small
  random perturbations to image positions to break up artificial "sweeping
  echoes" in highly symmetric rectangular rooms.
* **Late diffuse reverberation (RT)**: models scattered reflections across
  octave bands from 125 Hz up to Nyquist.
* **Air absorption**: setting ``Medium(air_absorption=True)`` applies
  distance- and frequency-dependent attenuation through air based on temperature
  and relative humidity.

See :doc:`pyroomacoustics.materials.database` for the built-in library of real
acoustic surface materials (carpets, plaster, glass, acoustic panels, etc.).

General 3D Rooms, Floor Plans, and Reflection Paths
---------------------------------------------------

Beyond rectangular rooms, :py:class:`~pyroomacoustics.simulation.geometry.RoomGeometry`
supports arbitrary 3D rooms built either by extruding a 2D polygon floor plan
(:py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.from_floorplan`)
or from a 3D triangular surface mesh
(:py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.from_mesh`):

.. code-block:: python

    # Extrude an L-shaped 2D floor plan to a 3.0 m ceiling height
    corners = [
        [0.0, 0.0],
        [7.0, 0.0],
        [7.0, 3.0],
        [4.0, 3.0],
        [4.0, 6.0],
        [0.0, 6.0],
    ]
    geom = pra.RoomGeometry.from_floorplan(
        corners,
        height=3.0,
        materials=pra.Material(energy_absorption=0.2, scattering=0.15),
    )

    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=[[1.5, 4.5, 1.5]],
        mics=[[5.5, 1.5, 1.2]],
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(),
        return_paths=True,
        seed=0,
    )

    # Inspect individual early reflection paths and visualize the room
    paths = result.ism_paths[0].reconstruct_paths(mic=0, max_order=2)
    pra.plot_scene(geom, sources=[[1.5, 4.5, 1.5]], mics=[[5.5, 1.5, 1.2]], result=result)

By default (``validate=True``), ``RoomGeometry`` checks that the room forms a
closed, non-degenerate enclosure with outward-pointing wall normals. When
importing external meshes whose face winding may be inconsistent, pass
``auto_orient=True`` to ``from_mesh`` (or call
:py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.oriented`).

Directional Sources, Microphones, and Binaural Arrays
-----------------------------------------------------

To give a source or microphone a directional response — such as a cardioid
microphone, a spherical-harmonics pattern, or a measured loudspeaker/HRTF SOFA
file — wrap its position in :py:class:`~pyroomacoustics.simulation.transducers.Source`
or :py:class:`~pyroomacoustics.simulation.transducers.Microphone`:

.. code-block:: python

    from pyroomacoustics.directivities import (
        CardioidFamily,
        DirectionVector,
        DirectivityPattern,
        MeasuredDirectivityFile,
        Rotation3D,
    )

    # Example 1: Directional cardioid source
    src_dir = CardioidFamily(
        orientation=DirectionVector(azimuth=0.0, colatitude=90.0, degrees=True),
        pattern_enum=DirectivityPattern.CARDIOID,
    )
    src = pra.Source([2.0, 2.0, 1.5], directivity=src_dir, name="talker")

    # Example 2: Co-located binaural receiver (left & right KEMAR HRTF)
    hrtf = MeasuredDirectivityFile(path="mit_kemar_normal_pinna.sofa", fs=16000)
    rot = Rotation3D([0.0], "z", degrees=True)
    binaural_mic = pra.Microphone(
        [5.0, 3.0, 1.5],
        directivity=[
            hrtf.get_mic_directivity("left", orientation=rot),
            hrtf.get_mic_directivity("right", orientation=rot),
        ],
        name="kemar_head",
    )

Passing a list of directivities to a single ``Microphone`` (or ``Source``)
models co-located multi-channel capsules — such as binaural ears, stereo
coincident pairs, or Ambisonics capsules — so their acoustic propagation paths
and diffuse-field arrivals stay physically coherent across channels. See
:doc:`pyroomacoustics.directivities` for all available directivity models.

Custom Mixing and Background Noise
----------------------------------

Propagation, source mixing, and background noise are cleanly separated on both
:py:class:`~pyroomacoustics.simulation.result.RIRResult` and
:py:class:`~pyroomacoustics.simulation.dynamic.DynamicResult`:

* :py:meth:`~pyroomacoustics.simulation.result.RIRResult.convolve` returns the
  per-source propagated signals (``premix``) of shape
  ``(n_sources, n_mics, n_samples)`` without summing or scaling them — ideal
  for source separation ground truth or custom gain/SIR weighting.
* :py:meth:`~pyroomacoustics.simulation.result.RIRResult.render` sums the
  propagated sources and optionally adds one or more
  :py:class:`~pyroomacoustics.simulation.noise.Noise` models
  (:py:class:`~pyroomacoustics.simulation.noise.WhiteNoise`,
  :py:class:`~pyroomacoustics.simulation.noise.ColoredNoise`,
  :py:class:`~pyroomacoustics.simulation.noise.DiffuseNoise`). Pass
  ``return_details=True`` to obtain a
  :py:class:`~pyroomacoustics.simulation.result.RenderResult` containing
  ``mix``, ``clean_mix``, ``premix``, and ``noise``.
* :py:meth:`~pyroomacoustics.simulation.result.RIRResult.generate_noise` and
  :py:meth:`~pyroomacoustics.simulation.result.RIRResult.add_noise` let you add
  calibrated noise to any custom-mixed microphone signal.

.. code-block:: python

    # Custom source weighting followed by calibrated spherical diffuse noise at 15 dB SNR
    premix = result.convolve([src1, src2], delays=[0.0, 0.25])
    clean_mix = premix[0] + 0.5 * premix[1]
    noisy_mix = result.add_noise(
        clean_mix,
        pra.DiffuseNoise(snr=15.0, field="spherical"),
        seed=7,
    )

Moving Sources and Receivers (Dynamic Auralization)
---------------------------------------------------

To simulate moving or rotating sources and microphones, attach a
:py:class:`~pyroomacoustics.simulation.trajectory.Trajectory` to any
:py:class:`~pyroomacoustics.simulation.transducers.Source` or
:py:class:`~pyroomacoustics.simulation.transducers.Microphone` (static and
moving transducers can be mixed freely) and call
:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic` (or
:py:meth:`~pyroomacoustics.simulation.simulator.Simulator.compute_dynamic`):

* **Direct sound & early reflections**: Continuously tracks moving reflection
  paths, physical Doppler shifts, and smooth fade-in/fade-out transitions when
  walls occlude a path in non-convex rooms.
* **Rotating directivities & SOFA HRTFs**: Transducer orientations rotate
  smoothly with the trajectory, decomposing measured HRTFs into phase-aligned
  spectral filters and smoothly interpolated interaural time delays so rapid
  head turns remain free of comb-filtering artifacts.
* **Diffuse late reverberation**: Samples late reverberation at coarse spatial
  and angular anchors along the motion path and blends the diffuse tail
  smoothly with equal-power crossfading. Enable at least
  ``ISMConfig(max_order=0)`` whenever coherent moving direct-sound propagation
  and Doppler shift are needed.

.. code-block:: python

    import numpy as np
    import pyroomacoustics as pra

    # Moving source passing a stationary stereo pair in a 3D shoebox room
    geom = pra.ShoeBoxGeometry(
        [8.0, 6.0, 3.2],
        materials=pra.Material(energy_absorption=0.25, scattering=0.2),
    )
    traj_src = pra.Trajectory.linear(
        start=[1.5, 1.5, 1.5], end=[6.5, 1.5, 1.5], duration=1.5
    )

    dyn = pra.compute_dynamic(
        geom,
        fs=44100,
        sources=pra.Source(traj_src),
        mics=[[4.0, 3.9, 1.5], [4.0, 4.1, 1.5]],
        ism=pra.ISMConfig(max_order=2),
        rt=pra.RayTracingConfig(n_rays=20000, receiver_radius=0.5),
        dynamic=pra.DynamicConfig(update_rate=200.0, rt_max_dist=0.5),
        seed=42,
    )

    # Render any dry source waveform through the precomputed dynamic scene
    t = np.arange(int(1.5 * 44100)) / 44100.0
    dry = np.sin(2.0 * np.pi * 1000.0 * t)
    mix = dyn.render(dry)  # shape (2, n_samples)

See ``examples/dynamic_moving_source.py`` and
``examples/directivities/dynamic_binaural_moving_head.py`` for complete
runnable scripts, including moving and rotating binaural KEMAR rendering in an
L-shaped room.

Reusing a Simulator Across Multiple Scenes
------------------------------------------

When generating datasets or sweeping over many source and microphone positions
inside the same room, create a
:py:class:`~pyroomacoustics.simulation.simulator.Simulator` once and call
:py:meth:`~pyroomacoustics.simulation.simulator.Simulator.compute_rir` or
:py:meth:`~pyroomacoustics.simulation.simulator.Simulator.compute_dynamic`
repeatedly. The room geometry is prepared once, each call is independent, and
passing an explicit ``seed`` guarantees reproducible results:

.. code-block:: python

    sim = pra.Simulator(
        geom,
        fs=16000,
        medium=pra.Medium(temperature=20.0, humidity=50.0, air_absorption=True),
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(n_rays=20000, receiver_radius=0.5),
    )

    res1 = sim.compute_rir(sources=[[2.0, 2.0, 1.5]], mics=[[6.0, 4.0, 1.2]], seed=0)
    res2 = sim.compute_rir(sources=[[3.0, 2.5, 1.5]], mics=[[6.0, 4.0, 1.2]], seed=1)

Migrating from the Legacy Room API
----------------------------------

The legacy :py:class:`~pyroomacoustics.room.Room`,
:py:class:`~pyroomacoustics.room.ShoeBox`, and
:py:class:`~pyroomacoustics.room.AnechoicRoom` classes remain available for 3D
rooms (see :doc:`pyroomacoustics.room`) and provide
:py:meth:`~pyroomacoustics.room.Room.to_geometry`,
:py:meth:`~pyroomacoustics.room.Room.to_simulator`, and
:py:meth:`~pyroomacoustics.room.Room.to_rir_result` bridges. Key differences
when moving to the current API:

* **Point lists instead of column matrices**: pass source and microphone
  positions as sequences of ``[x, y, z]`` points (shape ``(N, 3)``) rather than
  transposed ``(3, N)`` matrices.
* **Signals and delays are passed at render time**: compute RIRs once with
  ``compute_rir`` and pass dry waveforms and delays to ``result.render(...)``
  or ``result.convolve(...)``.
* **Explicit simulation parameters**: configure air properties, solver options,
  and random seeds via :py:class:`~pyroomacoustics.simulation.medium.Medium`,
  :py:class:`~pyroomacoustics.simulation.config.ISMConfig`,
  :py:class:`~pyroomacoustics.simulation.config.RayTracingConfig`,
  :py:class:`~pyroomacoustics.simulation.config.RIRConfig`, and ``seed=...``
  instead of modifying global ``pra.constants`` or ``pra.random``.
* **3D-first geometry**: extrude 2D floor plans into 3D with
  :py:meth:`~pyroomacoustics.simulation.geometry.RoomGeometry.from_floorplan`
  and use ``plot_scene(..., view="top")`` for 2D top-down views.

References
----------

.. [1] J. B. Allen and D. A. Berkley, "Image method for efficiently simulating
   small-room acoustics," *Journal of the Acoustical Society of America*,
   vol. 65, no. 4, pp. 943–950, 1979.
.. [2] D. Schröder, *Physically Based Real-Time Auralization of Interactive
   Virtual Environments*, Ph.D. thesis, RWTH Aachen University, 2011.
.. [3] M. Vorländer, *Auralization: Fundamentals of Acoustics, Modelling,
   Simulation, Algorithms and Acoustic Virtual Reality*, Springer, 2008.

API Reference
-------------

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
