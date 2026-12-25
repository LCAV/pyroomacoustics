Simulation and Control Parameters
=================================

In Pyroomacoustics, acoustic simulation settings are passed explicitly as
self-contained configuration objects to
:py:func:`~pyroomacoustics.simulation.simulator.compute_rir`,
:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`, or
:py:class:`~pyroomacoustics.simulation.simulator.Simulator`. Each configuration
object has sensible defaults, so you only need to specify the parameters you
want to customize:

.. code-block:: python

    import pyroomacoustics as pra

    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=[[2.0, 2.0, 1.5]],
        mics=[[6.0, 4.0, 1.2]],
        medium=pra.Medium(temperature=20.0, humidity=50.0, air_absorption=True),
        ism=pra.ISMConfig(max_order=3, use_rand_ism=True),
        rt=pra.RayTracingConfig(n_rays=20000, receiver_radius=0.5),
        rir=pra.RIRConfig(frac_delay_length=81, hpf_enable=True),
        seed=42,
    )

.. contents:: On this page
   :local:
   :depth: 2

Acoustic Medium (``Medium``)
----------------------------

:py:class:`~pyroomacoustics.simulation.medium.Medium` controls the physical
properties of the air inside the room:

* **Speed of sound** (``c``): Defaults to ``343.0`` m/s (dry air at 20 °C).
  When ``c`` is left as ``None`` and ``temperature`` and/or ``humidity`` are
  provided, the speed of sound is computed automatically from the atmospheric
  conditions.
* **Air absorption** (``air_absorption``): Disabled by default (``False``).
  Set ``air_absorption=True`` to apply distance- and frequency-dependent
  attenuation in air derived from ``temperature`` and ``humidity`` (especially
  noticeable at high frequencies and in large rooms). You can also supply a
  custom sequence of per-band attenuation coefficients together with
  ``air_absorption_center_freqs``.

.. autoclass:: pyroomacoustics.simulation.medium.Medium
   :members:
   :show-inheritance:

Image Source Model (``ISMConfig``)
----------------------------------

:py:class:`~pyroomacoustics.simulation.config.ISMConfig` configures the Image
Source Model (ISM), which computes exact specular reflections off the room
surfaces. Pass ``ism=None`` to disable ISM (for ray-tracing-only simulations).

Key mechanics and tuning tips:

* ``max_order`` (default ``3``): Maximum number of wall reflections per
  path. Setting ``max_order=0`` computes only the direct path. In **hybrid**
  mode (ISM + ray tracing), ``max_order=2`` or ``3`` captures the perceptually
  important early reflections while ray tracing handles the diffuse tail. In
  **ISM-only** mode, higher orders (often chosen with
  :py:func:`~pyroomacoustics.acoustics.inverse_sabine`) are used to capture the
  full reverberation decay.
* ``use_rand_ism`` (default ``False``) and ``max_rand_disp`` (default
  ``0.08`` m): In highly symmetric rectangular rooms, regular spacing of high-
  order image sources can cause metallic "sweeping echoes". Enabling
  ``use_rand_ism=True`` adds small random displacements (up to
  ``max_rand_disp`` meters per axis) to image source positions to suppress
  these echoes.

.. autoclass:: pyroomacoustics.simulation.config.ISMConfig
   :members:
   :show-inheritance:

Ray Tracing (``RayTracingConfig``)
----------------------------------

:py:class:`~pyroomacoustics.simulation.config.RayTracingConfig` configures
stochastic ray tracing (RT) for diffuse late reverberation and wall scattering.
Pass ``rt=None`` (the default in ``compute_rir``) to disable ray tracing, or
``rt=pra.RayTracingConfig(...)`` to enable it.

Key mechanics and tuning tips:

* ``n_rays`` (default ``None``): Number of energy rays launched from each
  source. When ``None``, Pyroomacoustics automatically chooses a ray count
  scaled to the room volume, ``receiver_radius``, speed of sound, and
  ``hist_bin_size`` so the late reverberation tail has consistent statistical
  smoothness. Increasing ``n_rays`` lowers stochastic variance at a linear
  increase in runtime.
* ``receiver_radius`` (default ``0.5`` m): Radius of the spherical energy
  detector placed around each microphone. Larger radii collect more ray hits
  (smoother energy curves with fewer rays) while smaller radii give finer
  spatial localization in small rooms or near walls.
* ``energy_thres`` (default ``1e-7``) and ``time_thres`` (default
  ``10.0`` s): Stopping criteria for each ray. A ray stops once its relative
  energy drops below ``energy_thres`` (``1e-7`` corresponds to −70 dB) or its
  travel time exceeds ``time_thres``. Increase ``time_thres`` when simulating
  very reverberant halls (RT60 > 10 s).
* ``hist_bin_size`` (default ``0.004`` s): Time resolution of the energy
  histogram used to build the diffuse tail impulse response.
* ``receiver_n_directions`` (default ``360``): Angular resolution on the
  sphere used to bin incoming diffuse ray directions for directional
  microphones (such as cardioids or SOFA HRTFs). Early specular reflections from
  ISM always use the full native directivity resolution.

.. autoclass:: pyroomacoustics.simulation.config.RayTracingConfig
   :members:
   :show-inheritance:

RIR Synthesis & Filtering (``RIRConfig``)
-----------------------------------------

:py:class:`~pyroomacoustics.simulation.config.RIRConfig` controls how reflection
arrivals are synthesized into discrete-time Room Impulse Responses, including
fractional-delay interpolation, multi-band filtering, and DC removal.

Key mechanics and tuning tips:

* **Fractional delays** (``frac_delay_length`` and ``sinc_lut_granularity``):
  Reflection arrival times rarely fall on exact sample instants, so each
  arrival is placed using a windowed-sinc fractional-delay filter of length
  ``frac_delay_length`` (default ``81`` samples, must be a positive odd
  integer). This introduces a constant global onset delay of
  ``frac_delay_length // 2`` samples (40 samples by default) across all
  channels. ``sinc_lut_granularity`` (default ``20``) sets the sub-sample
  phase spacing (``1 / sinc_lut_granularity`` samples).
* **High-pass filter** (``hpf_enable``, ``hpf_fc``, ``hpf_kwargs``):
  Because idealized specular wall reflections all have positive reflection
  gains at 0 Hz, pure ISM impulse responses exhibit an unphysical positive DC
  offset. By default (``hpf_enable=True``), a zero-phase high-pass filter at
  ``hpf_fc=10.0`` Hz removes this DC drift without affecting audible
  frequencies. Set ``hpf_enable=False`` if you need the raw unfiltered RIR.
* **Multi-band octave filters** (``min_phase``, ``octave_bands_base_freq``,
  ``octave_bands_per_octave``, ``octave_bands_n_fft``):
  When walls have frequency-dependent absorption or air absorption is enabled,
  reflections are filtered across octave bands starting at
  ``octave_bands_base_freq`` (default ``125.0`` Hz) up to Nyquist. Set
  ``octave_bands_per_octave=1`` (default) for full-octave bands or
  ``octave_bands_per_octave=3`` for 1/3-octave bands. When
  ``octave_bands_n_fft=None`` (default), the filterbank FFT size is chosen
  automatically (``512`` for standard full-octave bands, or the smallest
  power-of-two size that resolves the narrowest band with at least two FFT
  bins for 1/3-octave or low base frequencies). Set ``min_phase=True`` to use
  minimum-phase octave filters instead of linear-phase filters when minimal
  pre-ringing is desired.

.. autoclass:: pyroomacoustics.simulation.config.RIRConfig
   :members:
   :show-inheritance:

Dynamic Auralization (``DynamicConfig``)
----------------------------------------

:py:class:`~pyroomacoustics.simulation.config.DynamicConfig` controls
time-varying propagation when simulating moving or rotating sources and
microphones via
:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`.

Key mechanics and tuning tips:

* ``update_rate`` (default ``200.0`` Hz): Rate at which trajectories,
  reflection delays, wall visibility, and rotating directivities are sampled
  (every 5 ms by default). Increase for very fast trajectories or rapid head
  rotations.
* ``visibility_fade_time`` (default ``0.015`` s): Duration of the smooth
  raised-cosine fade applied when a moving source or reflection path crosses an
  occluding edge in a non-convex room, preventing clicks. Set to ``0.0`` for
  instant switching.
* ``rt_max_dist`` (default ``0.5`` m) and ``rt_max_angle`` (default
  ``20.0`` deg): Spatial displacement and angular rotation thresholds that
  determine how frequently coarse ray-tracing anchors are placed along a
  moving trajectory. Diffuse late reverberation is crossfaded smoothly with
  equal power between consecutive anchors.
* ``rt_hoa_order`` (default ``None``): Optional Ambisonics spherical harmonic
  order (:math:`N \ge 1`, e.g. ``1`` for FOA or ``3`` for 3rd-order HOA) for
  dynamic diffuse ray tracing. When set, late diffuse reverberation is
  synthesized in the world frame at spatial-only anchors (receiver rotations do
  not spawn extra RT anchors), rotated continuously at ``update_rate`` via
  exact Wigner-D matrices
  (:py:func:`~pyroomacoustics.directivities.harmonics.real_sh_rotation_matrix`),
  and decoded via Magnitude Least-Squares (MagLS) FIR filters
  (:py:func:`~pyroomacoustics.directivities.harmonics.compute_magls_decoder`)
  for measured directivities or exact analytical weights for omni,
  cardioid-family, and spherical-harmonic receivers.
* ``retarded_time_iters`` (default ``3``): Number of fixed-point iterations
  used to solve the retarded emission time equation
  :math:`t_e = t - d(t_e) / c` so moving sources exhibit physically accurate
  Doppler shifts.
* ``vdl_taps`` (default ``16``) and ``vdl_lut_phases`` (default
  ``1024``): Filter length and fractional-phase resolution of the continuous
  variable delay line used to render smoothly varying propagation delays.

.. autoclass:: pyroomacoustics.simulation.config.DynamicConfig
   :members:
   :show-inheritance:

Execution and Reproducibility Controls
--------------------------------------

In addition to the configuration objects above, three runtime arguments are
passed directly to :py:class:`~pyroomacoustics.simulation.simulator.Simulator`,
:py:func:`~pyroomacoustics.simulation.simulator.compute_rir`,
:py:func:`~pyroomacoustics.simulation.simulator.compute_dynamic`, or
``result.render(...)``:

* ``fs``: Discrete sampling frequency in Hz (for example ``16000``,
  ``44100``, or ``48000``).
* ``seed``: Random seed (integer, ``numpy.random.SeedSequence``, or
  ``numpy.random.Generator``) for deterministic, reproducible ray tracing,
  randomized ISM displacements, and background noise generation.
* ``num_threads``: Optional number of CPU worker threads to use during
  simulation and rendering. When omitted, defaults to the available CPU count
  (or the ``PRA_NUM_THREADS`` environment variable if set).

Legacy Global Configuration
---------------------------

.. automodule:: pyroomacoustics.parameters
    :members:
    :undoc-members:
    :show-inheritance:
