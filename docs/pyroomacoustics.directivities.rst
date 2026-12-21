Directional Sources and Receivers
=================================

.. automodule:: pyroomacoustics.directivities
   :undoc-members:
   :show-inheritance:

Overview of Transducer Types
----------------------------

Pyroomacoustics supports a full range of omnidirectional, analytic, spherical
harmonic, measured, and multi-channel co-located transducers for both sources
and microphones:

* **Omnidirectional (default)** — Equal sensitivity in all directions. Any
  ``[x, y, z]`` coordinate or transducer created with ``directivity=None`` is
  omnidirectional by default. You can also instantiate
  :py:class:`~pyroomacoustics.directivities.analytic.Omnidirectional`
  explicitly when you want a custom linear gain (see
  :ref:`directivities-analytic`).
* **Analytic Cardioid Family** — Frequency-independent, cylindrically symmetric
  polar patterns including
  :py:class:`~pyroomacoustics.directivities.analytic.Cardioid`,
  :py:class:`~pyroomacoustics.directivities.analytic.HyperCardioid`,
  :py:class:`~pyroomacoustics.directivities.analytic.SubCardioid`,
  :py:class:`~pyroomacoustics.directivities.analytic.FigureEight`, and
  arbitrary :py:class:`~pyroomacoustics.directivities.analytic.CardioidFamily`
  patterns (see :ref:`directivities-analytic`).
* **Real Spherical Harmonics (Ambisonics)** — 3D spherical harmonic directivity
  patterns (:py:class:`~pyroomacoustics.directivities.harmonics.RealSphericalHarmonicsDirectivity`)
  for First-Order (FOA) and Higher-Order Ambisonics (HOA) recording and
  radiation (see :ref:`directivities-harmonics`).
* **Measured Directivities (SOFA / HRTFs)** — Frequency-dependent directional
  impulse responses loaded from SOFA files (such as binaural head-related
  transfer functions, loudspeakers, or measured microphones) via
  :py:class:`~pyroomacoustics.directivities.measured.MeasuredDirectivityFile`
  and :py:class:`~pyroomacoustics.directivities.measured.MeasuredDirectivity`
  (see :ref:`directivities-measured`).
* **Co-located Multi-Channel Receivers & Sources** — Group multiple
  directivities (including ``None`` for omnidirectional capsules) at the same
  acoustic center on a single
  :py:class:`~pyroomacoustics.simulation.transducers.Microphone` or
  :py:class:`~pyroomacoustics.simulation.transducers.Source` for binaural
  heads, coincident stereo pairs (X/Y, Blumlein), or Ambisonics capsules (see
  :ref:`directivities-colocated`).
* **Orientations & Custom Directivities** — Point or rotate transducers in 3D
  with :py:class:`~pyroomacoustics.directivities.direction.DirectionVector` and
  :py:class:`~pyroomacoustics.directivities.direction.Rotation3D` (see
  :ref:`directivities-directions`), or implement your own directional model by
  subclassing :py:class:`~pyroomacoustics.directivities.base.Directivity` (see
  :ref:`directivities-custom`).

Quickstart: Cardioid Source and Binaural Head
---------------------------------------------

Here is a complete example simulating a shoebox room with a cardioid source and
a binaural dummy-head receiver (two co-located ears from the built-in MIT KEMAR
SOFA database):

.. code-block:: python

    import pyroomacoustics as pra
    from pyroomacoustics.directivities import (
        Cardioid,
        DirectionVector,
        MeasuredDirectivityFile,
        Rotation3D,
    )

    fs = 16000
    geom = pra.ShoeBoxGeometry(
        [5.0, 3.0, 3.0],
        materials=pra.Material(energy_absorption=0.25, scattering=0.15),
    )

    # Directional cardioid source
    src_dir = Cardioid(DirectionVector(azimuth=-65, colatitude=90), gain=1.0)
    source = pra.Source([3.75, 2.13, 1.41], directivity=src_dir, name="talker")

    # Binaural dummy-head receiver from the built-in MIT KEMAR SOFA database
    hrtf = MeasuredDirectivityFile(
        path="mit_kemar_normal_pinna.sofa",
        fs=fs,
        interp_order=12,
        interp_n_points=1000,
    )
    orientation = Rotation3D([30.0], "z", degrees=True)  # 30 deg yaw
    dir_left = hrtf.get_mic_directivity("left", orientation=orientation)
    dir_right = hrtf.get_mic_directivity("right", orientation=orientation)

    # Pass both ears on a single Microphone so they are modeled as co-located
    head = pra.Microphone(
        [1.05, 1.74, 1.81],
        directivity=[dir_left, dir_right],
        name="kemar_head",
    )

    result = pra.compute_rir(
        geom,
        fs=fs,
        sources=source,
        mics=head,
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(),
        seed=0,
    )

    # result.rirs has shape (2, 1, n_samples): channel 0 = left, channel 1 = right

.. _directivities-colocated:

Co-located Multi-Channel Receivers and Sources
----------------------------------------------

Many real-world acoustic receivers consist of multiple directional capsules
occupying the same acoustic reference point — for example:

* **Binaural heads (HRTFs)** with left and right ear responses,
* **Coincident stereo pairs** (such as X/Y or Blumlein cardioid/figure-eight
  microphones), and
* **Ambisonics (FOA / HOA) receivers** composed of spherical harmonic capsules.

In Pyroomacoustics, you model a co-located multi-channel receiver (or source)
by passing a **list of directivities** to a single
:py:class:`~pyroomacoustics.simulation.transducers.Microphone` (or
:py:class:`~pyroomacoustics.simulation.transducers.Source`):

.. code-block:: python

    import pyroomacoustics as pra
    from pyroomacoustics.directivities import Cardioid, DirectionVector

    # Coincident X/Y stereo pair at a single 3D position
    xy_pair = pra.Microphone(
        [4.0, 3.0, 1.5],
        directivity=[
            Cardioid(DirectionVector(azimuth=45, colatitude=90)),
            Cardioid(DirectionVector(azimuth=-45, colatitude=90)),
        ],
        name="xy_stereo",
    )

    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=[[2.0, 2.0, 1.5]],
        mics=[xy_pair, [6.0, 3.0, 1.5]],  # co-located stereo pair + 1 omni mic
        ism=pra.ISMConfig(max_order=3),
        rt=pra.RayTracingConfig(),
        seed=0,
    )

    # result.rirs has shape (3, 1, n_samples): 2 channels from xy_pair + 1 omni mic
    print(result.mic_channel_counts)  # (2, 1)
    xy_rirs = result.mic_rirs(0)      # shape (2, 1, n_samples)

Grouping co-located channels on a single transducer has two important benefits:

1. **Physical acoustic coherence in ray tracing**: All co-located channels
   share the exact same incoming diffuse ray arrival times and directions of
   arrival, preserving physically realistic binaural interaural coherence
   (IACC) and Ambisonics spatial cues instead of drawing independent random
   reverberation tails for each capsule.
2. **Rigid-body rotation in dynamic scenes**: When you attach a
   :py:class:`~pyroomacoustics.simulation.trajectory.Trajectory` with 3D
   orientations to a co-located ``Microphone`` or ``Source`` in
   :py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`, all
   channels translate and rotate together as a single rigid body.

.. note::

    You can also mix ``None`` (omnidirectional) and ``Directivity`` entries in
    the same list, or pass separate co-located ``Microphone`` objects at
    identical coordinates (they are automatically recognized as co-located
    during simulation). Use
    :py:attr:`~pyroomacoustics.simulation.result.RIRResult.mic_channel_counts`
    / :py:meth:`~pyroomacoustics.simulation.result.RIRResult.mic_rirs` (and the
    matching ``source_channel_counts`` / ``source_rirs`` helpers) to slice
    results cleanly per transducer.

.. _directivities-analytic:

Analytic Directional Responses
------------------------------

.. automodule:: pyroomacoustics.directivities.analytic
   :members:
   :undoc-members:
   :show-inheritance:

.. _directivities-harmonics:

Real Spherical Harmonics Directivities
--------------------------------------

.. automodule:: pyroomacoustics.directivities.harmonics
   :members:
   :undoc-members:
   :show-inheritance:

.. _directivities-measured:

Measured Directivities
----------------------

.. automodule:: pyroomacoustics.directivities.measured
   :members:
   :undoc-members:
   :show-inheritance:

Built-in SOFA Files Database
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: pyroomacoustics.datasets.sofa
   :members: SOFADatabase, get_sofa_db
   :noindex:


Reading Other or Custom File Types
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It is possible to read other file types by providing a custom reader function to
:py:class:`~pyroomacoustics.directivities.measured.MeasuredDirectivityFile` with the
argument ``file_reader_callback``.
The function should have the same signature as :py:func:`~pyroomacoustics.directivities.sofa.open_sofa_file`.


SOFA File Readers
.................

.. automodule:: pyroomacoustics.directivities.sofa
   :members:
   :show-inheritance:

.. _directivities-directions:

Specifying Object Directions
----------------------------

.. automodule:: pyroomacoustics.directivities.direction
   :members:
   :show-inheritance:

.. _directivities-custom:

Creating New Types of Directivities
-----------------------------------

.. automodule:: pyroomacoustics.directivities.base
   :members:
   :undoc-members:
   :show-inheritance:

Spherical Interpolation
-----------------------

.. automodule:: pyroomacoustics.directivities.interp
   :members: spherical_interpolation

Numerical Spherical Integral
----------------------------

.. automodule:: pyroomacoustics.directivities.integration
   :members: spherical_integral
