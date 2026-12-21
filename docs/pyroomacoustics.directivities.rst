Directional Sources and Receivers
=================================

.. automodule:: pyroomacoustics.directivities
   :undoc-members:
   :show-inheritance:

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

Analytic Directional Responses
------------------------------

.. automodule:: pyroomacoustics.directivities.analytic
   :members:
   :undoc-members:
   :show-inheritance:

Real Spherical Harmonics Directivities
--------------------------------------

.. automodule:: pyroomacoustics.directivities.harmonics
   :members:
   :undoc-members:
   :show-inheritance:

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


Specifying Object Directions
----------------------------

.. automodule:: pyroomacoustics.directivities.direction
   :members:
   :show-inheritance:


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
