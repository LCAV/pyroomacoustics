Changelog
=========

All notable changes to `pyroomacoustics
<https://github.com/LCAV/pyroomacoustics>`_ will be documented in this file.

The format is based on `Keep a
Changelog <http://keepachangelog.com/en/1.0.0/>`__ and this project
adheres to `Semantic Versioning <http://semver.org/spec/v2.0.0.html>`_.

`Unreleased`_
-------------

This release introduces a major redesign of Pyroomacoustics' room acoustics
simulation workflow, adds dynamic moving-scene auralization, and delivers large
speedups and accuracy fixes for 3D and binaural rooms:

- **New 3D Room Simulation API**: A cleaner, thread-safe interface
  (``ShoeBoxGeometry``, ``RoomGeometry``, ``AnechoicGeometry``, ``Medium``,
  ``Source``, ``Microphone``, ``Simulator``, ``compute_rir``, and
  ``RIRResult``) that separates room geometry, solver settings, RIR
  computation, and audio rendering — with explicit configuration objects
  instead of global state. Existing 3D ``Room`` / ``ShoeBox`` code continues to
  work via the legacy API.
- **Moving Sources & Receivers (Dynamic Auralization)**: Attach 3D position and
  orientation ``Trajectory`` objects to any source or microphone and render
  moving scenes with ``compute_dynamic`` — including accurate Doppler shifts,
  smooth occlusion fades in non-convex rooms, comb-filter-free rotating SOFA
  HRTFs, and smooth time-varying late reverberation.
- **Decoupled Mixing & Background Noise**: Render arbitrary dry signals, onset
  delays, custom source mixes, and calibrated background noise
  (``WhiteNoise``, ``ColoredNoise``, and spatially coherent ``DiffuseNoise``)
  without re-running the acoustic solver.
- **Co-located Multi-Channel Receivers & Major Speedups**: Attach lists of
  directivities to a single ``Microphone`` or ``Source`` for binaural heads,
  coincident stereo pairs, or Ambisonics capsules with physically coherent
  diffuse reverberation, alongside large deterministic multi-threaded speedups
  for binaural/directional ray tracing, general-mesh ISM, and RIR synthesis.
- **3D Mesh Validation & Path Inspection**: Automatic geometry validation and
  optional outward-normal fixing for imported 3D rooms and meshes, plus
  on-demand 3D reflection path reconstruction (``ISMPaths``).
- **Important Changes & Fixes**: 2D room simulation has been removed in favor
  of 3D rooms (extrude 2D floor plans with ``RoomGeometry.from_floorplan``; 2D
  array helpers for DOA and beamforming are unchanged). Also fixes ray-tracing
  scattering energy double-counting and updates MIT KEMAR SOFA links to HTTPS.

Added
~~~~~

- New stateless, thread-safe 3D simulation API in ``pyroomacoustics.simulation``
  (re-exported at top-level ``pyroomacoustics``), separating pure room geometry
  (``RoomGeometry``, ``ShoeBoxGeometry``, ``AnechoicGeometry``), acoustic
  medium (``Medium``), signal-free transducers (``Source``, ``Microphone``),
  typed configuration dataclasses (``ISMConfig``, ``RayTracingConfig``,
  ``RIRConfig``), reusable compiled ``Simulator`` (plus one-line
  ``compute_rir`` shortcut), signal-independent ``RIRResult`` (with
  ``.render(...)``, ``.measure_rt60(...)``, ``.to_jagged()``, and
  ``return_components`` / ``return_paths``), and ``plot_scene`` (``3d`` and
  ``top`` views) / ``plot_rir``. Uses canonical row-major ``(N, 3)`` arrays
  and zero global state (no reads from ``constants`` or global ``random``).
- New immutable, thread-safe 3D C++ ``libroom.Geometry`` (with ``MicSpec3D``,
  ``RTParams``, ``ISMResult``, and ``RTResult``) providing strictly ``const``
  ``contains``, ``image_source_model``, and deterministically seeded chunked
  multi-threaded ``ray_tracing``.
- Added ``Room.to_geometry()``, ``Room.to_simulator()``, and
  ``Room.to_rir_result()`` bridge methods for 3D legacy rooms, and unified
  ``Room.simulate()`` convolution through ``RIRResult.convolve()``.
- Added 3D room geometry & triangular mesh validation and automatic
  outward-normal orientation: ``GeometryValidationReport``, ``validate_mesh``,
  ``orient_mesh``, ``validate_walls``, ``orient_walls``,
  ``RoomGeometry.validate()``, and ``RoomGeometry.oriented()``, plus
  ``validate=True``, ``auto_orient=False``, and ``tol=1e-5`` parameters on
  ``RoomGeometry.from_mesh`` and ``Room.from_mesh`` (and ``validate=True``,
  ``tol=1e-5`` on ``RoomGeometry``), rejecting open, non-manifold, degenerate,
  non-planar, or inward-wound geometries by default while supporting
  multi-shell rooms with inner obstacle cavities, unwelded STL vertices, and
  polygon T-junctions. ``Simulator`` now also rejects non-positive-volume
  geometries for both ISM and ray tracing.
- Added on-demand ISM reflection wall-sequence and 3D bounce-point path
  reconstruction (``ReflectionPath``, ``ISMPaths.reconstruct_path()``,
  ``ISMPaths.reconstruct_paths()``, and ``ISMPaths.wall_sequence()``) using
  analytical slab back-tracing for ``ShoeBoxGeometry`` and recorded ancestor
  wall chains for general 3D rooms (supporting non-convex rooms with occluded
  intermediate image sources), plus pickle/``deepcopy`` support on
  ``RoomGeometry`` and ``RIRResult``. Also fixed legacy
  ``SoundSource.wall_sequence()`` to return source-to-microphone wall indices
  on general 3D rooms and raise a clear ``ValueError`` for ambiguous ShoeBox
  reflections (`#455 <https://github.com/LCAV/pyroomacoustics/issues/455>`_).
- Decoupled signal propagation, mixing, and background noise in the stateless
  3D API, and added a modular, stateless ``Noise`` hierarchy
  (``pyroomacoustics.simulation.noise``, re-exported at top level, inspired by
  `#296 <https://github.com/LCAV/pyroomacoustics/pull/296>`_):
  ``RIRResult.convolve()``, ``RIRResult.generate_noise()``,
  ``RIRResult.add_noise()``, simplified ``RIRResult.render(signals, *, delays=None, noise=None, seed=None, return_details=False)``
  (returning ``RenderResult`` when ``return_details=True``, with ``sigma2_awgn``
  and implicit source rescaling removed), ``Noise``, ``WhiteNoise``,
  ``ColoredNoise`` (:math:`1/f^\beta` power-law noise), ``DiffuseNoise``
  (spherical :math:`\operatorname{sinc}(2 f d / c)` and cylindrical
  :math:`J_0(2 \pi f d / c)` coherent diffuse fields, rejecting directional
  microphones unless ``allow_directional=True``), plus ``compute_power``,
  ``compute_rms``, ``compute_snr``, ``scale_signal``, and ``mix_signal_noise``.
  Legacy ``Room.simulate()`` remains backwards-compatible.
- Updated Sphinx documentation (``docs/pyroomacoustics.simulation*.rst``,
  ``README.rst``, ``pyroomacoustics/room.py``) and tracked simulation examples
  in ``examples/`` for the stateless 3D simulation API, and fixed ReadTheDocs
  Sphinx builds when ``pyroomacoustics/version.py`` is absent.
- Replaced static equal ray splits with a shared dynamic deterministic chunked
  ray-tracing scheduler (``parallel_rt.hpp``) with chunk-ordered hit reduction
  in both ``libroom.Geometry.ray_tracing`` and legacy ``libroom.Room.ray_tracing``,
  eliminating hybrid-CPU P/E-core tail latency, removing ``n_workers`` copies
  of directional histogram grids, and guaranteeing bit-for-bit identical
  histograms across any ``num_threads``.
- Extended ``Microphone.directivity`` and ``Source.directivity`` to accept
  sequences of ``Directivity`` / ``None`` for co-located multi-channel
  transducers (binaural HRTF pairs, stereo coincident pairs, FOA/HOA capsules),
  with ``RIRResult.mic_channel_counts``, ``RIRResult.source_channel_counts``,
  and ``mic_rirs()`` / ``source_rirs()`` slicing helpers while keeping
  ``RIRResult.rirs`` 3D ``(n_rx_channels, n_tx_channels, n_samples)``.
- Added co-located receiver and source deduplication in ``Simulator`` (ISM
  geometry and RT ray tracing run once per unique position/grid; co-located
  receiver channels share Poisson arrival times, signs, and drawn DOA indices
  for physical binaural IACC / Ambisonics coherence) and replaced ``O(n_dirs * n_deltas)``
  CDF materialization in ``directional_sequence`` with per-bin ``searchsorted``.
- Accelerated dense directional & binaural ray tracing:
  ``MeasuredDirectivity`` and ``MeasuredDirectivityFile`` now share a single
  head-local spherical KD-tree (rotating query vectors by :math:`R^\top` on
  lookup) with lazy, vectorized, read-only band-energy caching;
  ``libroom.Geometry.ray_tracing`` now shares ``libroom.DirectionGrid`` KD-trees
  across positions and rotated orientations and accumulates compact marginal
  ``band_histograms`` / ``dir_histograms`` directly in C++;
  ``libroom.sample_directional_cdf`` and ``libroom.directional_delay_sum`` move
  directional CDF binary search and indexed multi-threaded FMA synthesis into
  C++; and ``RayTracingConfig.receiver_n_directions`` (default ``360``) caps
  late diffuse ray-tracing binning for dense measured directivities while
  keeping full measured resolution for early ISM reflections. Also fixed two
  bugs in ``directional_sequence`` (absolute time-bin indexing without ``t0``
  shift, and exact arrival-count normalization via ``np.bincount`` to eliminate
  pulse-collision energy bias at low sampling rates).
- Parallelized general-mesh ISM and multi-channel RIR synthesis:
  ``libroom.Geometry.image_source_model`` now accepts ``num_threads`` and
  dynamically parallelizes independent first-order wall subtrees across worker
  threads with deterministic wall-ordered merging (bit-for-bit invariant across
  ``num_threads``; also zeroing ``source_directions`` for non-visible mics);
  ``AntoniOctaveFilterBank.synthesis`` caches read-only per-band unit-impulse
  basis responses and evaluates batches via BLAS-free ``np.einsum`` (eliminating
  redundant FFTs and thread-pool BLAS contention); ``compute_ism_rir`` runs
  ``multi_convolve`` in ``float32`` via ``scipy.fft`` with ``workers``; and
  ``Simulator.compute_rir`` parallelizes Stage 3 RT synthesis (with
  deterministic per-job RNG seeds) and ``(rx, tx)`` ISM/HPF synthesis across
  threads.
- Added moving-source and moving-receiver dynamic ISM auralization to the
  stateless 3D API (PR 3A):

  - ``Trajectory`` (immutable keyframe 3D positions with linear or cubic spline
    interpolation, quaternion SLERP orientations, analytic ``velocity_at``,
    rigid-array ``with_offset``, and ``linear`` / ``circular`` /
    ``from_callable`` constructors), plus ``Trajectory`` support in ``Source``
    and ``Microphone`` (with rigid-body directivity rotation composition
    :math:`R_{\mathrm{eff}}(t) = R_{\mathrm{traj}}(t) R_{\mathrm{dir}}`).
  - ``DynamicConfig``, ``DynamicResult`` (``convolve``, ``render``,
    ``generate_noise``, ``add_noise`` with ``RenderResult`` and ``Noise``
    integration), ``Simulator.compute_dynamic()``, and top-level
    ``compute_dynamic()`` for omni and scalar analytical directivities, with
    retarded-time fixed-point emission, ShoeBox and general-mesh affine wall-
    sequence tracking, and raised-cosine BVH occlusion gating.
  - Multi-threaded C++ ``libroom.vdl_render`` (cached Kaiser-windowed sinc
    Variable Delay Line, bit-for-bit deterministic across ``num_threads``) and
    batch ``libroom.Geometry.check_path_visibility``.
- Extended dynamic auralization (``Simulator.compute_dynamic()`` /
  ``DynamicResult``) with time-varying ``MeasuredDirectivity`` (SOFA HRTFs and
  measured source IRs) and coarse-anchor dynamic ray tracing (PR 3B):

  - Added lazy, thread-safe, shared head-local spherical Delaunay triangulation
    and real-cepstrum minimum-phase + low-pass cross-correlation fractional
    onset delay decomposition on ``MeasuredDirectivity`` (with
    ``MeasuredDirectivity.with_orientation()`` and ``Rotation3D.from_matrix()``).
  - Routed smoothly interpolated HRTF/measured onset delays directly through the
    C++ VDL and rendered phase-aligned minimum-phase filters via batched FFT
    overlap-add with raised-cosine output crossfading (eliminating ITD
    comb-filter notches during rapid head/source motion).
  - Added coarse spatial/angular RT anchor selection (``rt_max_dist`` /
    ``rt_max_angle``), deterministic zero-latency (``fdl=0``) RT synthesis at
    each anchor with rigid-body rotated directivities, and equal-power
    (:math:`\cos / \sin`) output crossfading in ``DynamicResult`` (supporting
    both hybrid ISM+RT and RT-only dynamic scenes).
- Added Sphinx documentation and runnable examples for dynamic auralization
  (``docs/pyroomacoustics.simulation.trajectory.rst``,
  ``docs/pyroomacoustics.simulation.dynamic.rst``,
  ``examples/dynamic_moving_source.py``, and
  ``examples/directivities/dynamic_binaural_moving_head.py``) (PR 3C).
- Added 1/3-octave filterbank support via
  ``RIRConfig(octave_bands_per_octave=3)`` (alongside the default full-octave
  ``1``) with automatic power-of-two ``octave_bands_n_fft`` sizing and
  validation via ``RIRConfig.build_octave_bands(fs)``, propagated the
  simulator's ``octave_bands`` filterbank directly into
  ``MeasuredDirectivity.sample_rays(octave_bands=...)`` (removing global
  ``constants`` lookups and supporting band-agnostic reuse across simulators),
  and enforced ``self.n_fft`` as a minimum FFT size in
  ``AntoniOctaveFilterBank`` for short impulse responses. Originally proposed
  by @throni3git in PR #523.
- Added optional FOA/HOA diffuse ray-tracing rendering for dynamic scenes via
  ``DynamicConfig(rt_hoa_order=N)`` (with ``N >= 1``, e.g., ``1`` for FOA or
  ``3`` for 3rd-order HOA), synthesizing world-frame Ambisonics RT tails at
  spatial-only anchors, rotating continuously at ``update_rate`` into each
  receiver's frame via exact real Wigner-D matrices, and decoding with
  Magnitude Least-Squares (MagLS) FIR filters for ``MeasuredDirectivity``
  (SOFA HRTFs) or exact analytical SH weights for omni, cardioid-family, and
  ``RealSphericalHarmonicsDirectivity`` receivers. Exposed standalone
  ``real_sh_rotation_matrix``, ``AmbisonicsDecoder``, and
  ``compute_magls_decoder`` in ``pyroomacoustics.directivities.harmonics`` (and
  ``pyroomacoustics.directivities``). Also added a static-source single-pass RT
  optimization in ``Simulator.compute_dynamic`` that batches all unique
  receiver anchor probes into one C++ ``ray_tracing`` pass per static source
  (in both coarse-anchor and HOA modes).

Fixed
~~~~~

- Updated MIT KEMAR SOFA database URLs in ``pyroomacoustics/data/sofa_files.json``
  from ``http://`` to ``https://`` because ``sofacoustics.org`` now rejects plain
  HTTP requests with HTTP 403 Forbidden
  (`#511 <https://github.com/LCAV/pyroomacoustics/pull/511>`__).
- Fixed ray-tracing scattering energy double-counting and premature diffuse-rain
  cutoff reported by Hubert Potomski (`@hubert12399
  <https://github.com/hubert12399>`__) in `#507
  <https://github.com/LCAV/pyroomacoustics/issues/507>`__ (both in
  ``libroom.Geometry`` and legacy ``libroom.Room``):

  - Added per-ray ``specular_part`` weighting on receiver sphere hits
    (``0`` on the diffuse Russian-roulette branch, ``(1 - s_band) /
    (1 - average_scatter)`` on the specular branch) so scattered energy
    already delivered by diffuse rain is not counted twice.
  - Removed the absolute ``energy_thres`` cutoff in ``scat_ray_impl`` so
    diffuse rain remains active until the ray itself terminates at the relative
    threshold, and rationalized ``p_hit`` / ``p_hit_equal`` to avoid
    catastrophic cancellation at large ``r / R``.

Removed
~~~~~~~

- Removed 2D room simulation support from both the C++ engine
  (``libroom.Room2D``, ``libroom.Wall2D``, ``libroom.Microphone2D``) and the
  Python API (2D ``ShoeBox``, ``AnechoicRoom(dim=2)``, ``wall_factory`` with 2D
  corners, and 2D room plotting/simulation paths). Creating a 3D room from a 2D
  floor polygon via ``Room.from_corners(...).extrude(height)`` (and the new
  ``RoomGeometry.from_floorplan(...)``) continues to work, as do 2D microphone
  array geometry helpers for DOA and beamforming.
- Removed the legacy ``pyroomacoustics.multirate`` module (``frac_delay``,
  ``low_pass``, and ``multirate.resample``). Use
  ``pyroomacoustics.utilities.resample`` (backed by ``soxr``, ``samplerate``,
  or ``scipy.signal.resample_poly``) for audio resampling instead.


`0.11.0`_ - 2026-12-12
----------------------

Added
~~~~~

- Integration of `tinybvh <https://github.com/jbikker/tinybvh>`_ 4-wide SIMD
  flat-array BVH to accelerate 3D ray tracing, scattered shadow rays, image
  source obstruction checks, and point-in-room queries in the C++ engine.
- Multi-threaded ray tracing in the C++ engine respecting
  ``constants.get("num_threads")``.
- Added ``Room.from_mesh`` class method to construct 3D rooms directly from
  triangular meshes (``vertices``, ``faces``, ``materials``).
- Added ``orientation`` parameter to ``RealSphericalHarmonicsDirectivity`` object.
- Added ``per_band`` option to ``Room.rt60_theory`` to return per-octave-band
  theoretical RT60 values
  (`#481 <https://github.com/LCAV/pyroomacoustics/pull/481>`__).
- Accelerated ``ShoeBox`` and general room simulations:

  - Vectorized ray-tracing RIR synthesis (``directional_sequence``,
    ``interp_hist``, and single-call octave-band analysis in ``simulation/rt.py``).
  - Cached ``AntoniOctaveFilterBank`` spectral windows, replaced the
    wavelet roundtrip in ``analysis()`` with direct spectral filtering, and
    added single-IFFT ``combine_bands()`` for multi-band ISM RIRs.
  - Cached transposed Hann-windowed SIMD sinc LUTs, added a single-threaded
    fast path and 2D multi-band support in ``libroom.rir_builder``.
  - Replaced ``ShoeBox`` ray intersection with zero-allocation analytical slab
    intersection, reused per-worker scratch buffers in ray tracing, and
    rewrote ``image_source_shoebox`` to write directly into flat matrices.
  - Batched FFT convolution per source across microphones in ``Room.simulate()``.

Fixed
~~~~~

- Fixed far-field beamforming with multiple source images. Each image now uses its own direction, phase reference, and spreading distance.
- Fix ``BlockRLS`` keeping every desired-signal sample in its internal buffer,
  which made memory grow without bound with the number of processed samples.
  ``Buffer.flush(0)`` is now a no-op instead of raising ``ValueError``.
- Fix missing late reverberation tail in ray-traced RIRs for sources close to
  the microphone by replacing the frozen-rate sampler in ``rt.poisson_sequence``
  with exact vectorized Lewis-Shedler thinning
  (`#460 <https://github.com/LCAV/pyroomacoustics/issues/460>`_).
- Fix 2D ``ShoeBox`` ray-tracing wall-index mapping in ``libroom`` (walls were
  indexed in ``[west, east, south, north]`` order instead of
  ``[south, east, north, west]``).
- Fix off-by-one trailing pad in ``rt.interp_hist`` (last ``pad`` samples were
  zero instead of repeating the last bin value) and missing ``throw`` keywords
  on invalid dtype checks in ``rir_builder.cpp``.
- Preserve NLMS and normalized BlockLMS coefficients when input vectors have zero energy.
- Fix a ``NameError`` in ``examples/doa_algorithms.py`` by printing the
  configured ``use_anechoic_class`` flag (`#454 <https://github.com/LCAV/pyroomacoustics/issues/454>`_).
- Use the selected resampling backend when microphones record at a different sampling rate.
- `spiral_2D_array` now correctly uses the ``center`` parameter. Previously, it always returned the array at the origin. (`#413 <https://github.com/LCAV/pyroomacoustics/issues/413>`_).
- ``to_float32`` no longer produces ``nan``/``inf`` for unsigned-integer input (e.g. 8-bit WAV read as ``uint8``). Unsigned PCM is now centered and scaled correctly instead of dividing by zero.
- ``Room.plot`` no longer fails with ``AttributeError`` when a source or microphone has a measured (SOFA) directivity. ``MeasuredDirectivity`` now has a ``plot_response`` method like the analytic directivities, drawing the normalized magnitude at one frequency bin (1 kHz by default). (`#391 <https://github.com/LCAV/pyroomacoustics/issues/391>`_).
- Corrected the speaker metadata in the CMU ARCTIC dataset to match the official festvox listing: ``fem`` accent is now ``German`` (was ``Irish``), ``rxr`` accent is now ``Israeli`` (was ``Dutch``), and ``slp`` sex is now ``male`` (was ``female``). (`#359 <https://github.com/LCAV/pyroomacoustics/issues/359>`_).
- The iterative Wiener filter (``denoise.iterative_wiener``) no longer scales its output down by ``sqrt(frame_len)``. The enhanced signal now keeps the same amplitude as the input. (`#420 <https://github.com/LCAV/pyroomacoustics/issues/420>`_).
- ``CardioidFamily.get_azimuth`` and ``CardioidFamily.get_colatitude`` no longer raise ``TypeError`` (the ``degrees`` flag was passed twice to ``DirectionVector``). This also fixes the title of ``CardioidFamily.plot``.
- ``Room.compute_rir`` no longer raises ``ValueError: zero-size array to reduction operation maximum`` when a microphone sees no image source of a source (e.g. in a non-convex room with a low ``max_order``). ``compute_ism_rir`` now returns a silent impulse response for such a dead channel. (`#441 <https://github.com/LCAV/pyroomacoustics/issues/441>`_).
- ``rt60_eyring`` now adds the air absorption term instead of subtracting it, so the RT60 decreases with air attenuation (`#453 <https://github.com/LCAV/pyroomacoustics/issues/453>`_).
- ``open_sofa_file`` (used by ``MeasuredDirectivityFile``) now closes the SOFA file once it has been read, including when reading fails. Previously the netCDF4 handle was left open, which could crash scripts loading many SOFA files (`#410 <https://github.com/LCAV/pyroomacoustics/issues/410>`_).
- ``MicrophoneArray.to_wav`` now converts float signals to integer PCM properly. ``bitdepth=np.int8`` no longer raises (it writes unsigned 8-bit PCM), ``norm=False`` with an integer bitdepth no longer writes an all-zero file, and samples are rounded instead of truncated (removing a sign-dependent bias). ``to_16b`` rounds as well.
- The default ``num_threads`` constant now respects the ``OMP_NUM_THREADS`` and
  ``MKL_NUM_THREADS`` environment variables, as documented. Previously they were
  ignored and the number of CPU cores was always used.
- Fixes the double counting of the specular paths at order ``max_order`` in
  hybrid image source / ray tracing simulations. These paths were produced by
  the image source model and logged again by the ray tracer.
- Assigning ``room.air_absorption`` no longer breaks the simulation later with ``TypeError: 'bool' object is not subscriptable``. ``True`` now calls ``set_air_absorption()``, ``False`` or ``None`` calls ``unset_air_absorption()``, and an array of coefficients calls ``set_air_absorption(coefficients=...)`` (`#379 <https://github.com/LCAV/pyroomacoustics/issues/379>`_).
- ``unset_air_absorption()`` now actually removes air absorption from ``compute_rir()`` and ``rt60_theory()``. Previously it only cleared a flag that the simulation never read, and ``room.air_absorption`` now reads ``None`` after it (`#456 <https://github.com/LCAV/pyroomacoustics/issues/456>`_).
- Fix ``Room.rt60_theory`` for rooms with air absorption, heterogeneous wall
  absorption, and multiband materials: air absorption is no longer multiplied
  by the number of walls, single-band walls with ``air_absorption=True`` are
  handled properly, Eyring's formula now uses area-weighted mean absorption
  across walls, and broadband multiband RT60 is aggregated via the exact
  theoretical multiband Schroeder energy decay curve (``-5 dB`` to ``-65 dB``)
  instead of a harmonic mean
  (`#481 <https://github.com/LCAV/pyroomacoustics/pull/481>`__).
- Replace vector-mixing ray-tracing scattering with stochastic
  (Russian-roulette) scattering in ``libroom``, eliminating the normal-focusing
  angular bias and improving RT60 accuracy and ray-tracing speed
  (`#475 <https://github.com/LCAV/pyroomacoustics/issues/475>`__).
- The package metadata now declares the license with the SPDX expression
  ``MIT`` (PEP 639). Previously the ``License`` field held the full text of
  the license file.
- ``mfcc`` no longer raises ``TypeError: analysis() got an unexpected keyword
  argument 'transform'``. It passed a leftover ``transform`` argument from the
  removed ``pyroomacoustics.stft`` module to ``transform.stft.analysis``.
- ``create_noisy_signal`` no longer raises ``ValueError: operands could not be
  broadcast together`` when ``offset`` is given. The clean signal is now
  delayed by ``offset`` before the noise is added, so the noisy signal, the
  clean signal and the noise have the same length.
- ``time_dB`` no longer raises ``TypeError: unsupported operand type(s) for +:
  'range' and 'range'`` when it builds the y-axis tick labels.


`0.10.1`_ - 2026-05-01
----------------------

Added
~~~~~~~

- Added a boolean flag ``plot_walls`` to toggle wall rendering in ``Room.plot``.
- Set the ``plot_walls`` to ``False`` for ``AnechoicRoom`` by default.

Changed
~~~~~~~

- Removed the deprecated ``absorption`` parameter from ``ShoeBox``,
  ``Room.from_corners``, and ``Room.extrude``.
- Modernized the build system to use ``pyproject.toml`` and ``CMake``.
- External dependencies (``Eigen``, ``nanoflann``, ``pybind11``) are now
  automatically managed via CMake's ``FetchContent``.
- Switched to dynamic versioning using ``setuptools_scm``.
- Relocated the test suite from the source package to a top-level ``tests/`` directory.
- Update the continuous integration to use cibuildwheel to handle all platforms
  including manylinux.
- The location of the SOFA files can be specified by the
  ``PYROOMACOUSTICS_DATA_PATH`` environment variable.

Bugfix
~~~~~~

- Fixes NaNs that may appear in RT histogram in some cases (issue #433). Thanks @jguice.


`0.10.0`_ - 2026-04-01
----------------------

`Ray Tracing Directivity`
~~~~~~~~~~~~~~~~~~~~~~~~~

This new release introduces source and receiver directivities for the ray
tracing simulation engine.

- Support for source directivities in non-shoebox rooms using the images source
  model.

- New ``pyroomacoustics.random`` module that provides some primitives for
  sampling at random from arbitrary distributions on the sphere. This is used
  for source directivities in the ray tracing simulator.

- New octave filter bank with energy conservation and perfect reconstruction
  described in Antoni, "Orthogonal-like fractional-octave-band filters," 2009.
  The filter bank is implemented in
  ``pyroomacoustics.acoustics.AntoniOctaveFilterBank``.

- A method ``sample_rays`` is added to the ``Directivity`` objects to provide a
  unified interface to sample rays of sources used for ray tracing.

- The class ``directivities.SphericalHistogram`` allows to collect and display
  histograms on the sphere which can be useful to visualize and test
  directivities.

Added
~~~~~

- A new ``random`` sub-module that contains a Numpy random number generator to use
  package wide and some methods to set the seeds for this generator and that of
  the libroom module.

- New methods to sample from spherical distributions either analytically, or by
  rejection sampling are provided in ``random``.

Changed
~~~~~~~

- Bumped the numpy requirement to v1.17.0 to use the ``numpy.random.Generator`` objects.

- Adds random "bending" of the rays to account for scattering in the ray tracing.

- Refactor the way the RIR is weighted with the histogram in simulation/rt.py.

- Improves ``pra.experimental.measure_rt60``: Compute the T60 using a fit. Default is
  log-domain. Adds option to fit in linear domain.

- Add Directivity pattern for real spherical harmonics. 

- Flip the settings to use ``octave_bands_keep_dc=True`` by default. There should be
  minimal change due to the introduction of the high-pass filter in `0.9.0`_.

Bugfix
~~~~~~

- Fixes the lowest octave band filter that was malformed when using
  ``octave_bands_keep_dc=True``.

- Fixes the computation of the octave band widths that were not correct for the lowest
  and high bands.

- In ``doa.py``, the ``ax.xaxis.grid`` and ``ax.yaxis.grid`` parameters were changed from ``b`` to ``visible``.

- Fixes ``MicrophoneArray.append(MicrophoneArray) AttributeError: 'MicrophoneArray'
  object has no attribute 'shape'.``

- Fixes issue #421: When generating a highpass filtered room impulse response make
  sure that the output is a memory contiguous NumPy array.


`0.9.0`_ - 2025-12-07
---------------------

Changed
~~~~~~~

- Adds a highpass filter on by default on all the computed RIR. This avoids artifacts
  where the RIR gets a large DC offsets when the reflections are very dense.
  The highpass filter is controlled by the global option 'rir_hpf_enable'. In addition,
  the cut-off frequency and the parameters of the filters can be set via the options
  'rir_hpf_fc' and 'rir_hpf_kwargs', respectively.

Bugfix
~~~~~~

- Fixes a bug that would decrease the energy of every ray by the scattering coefficient
  at every reflection when using scattering > 0.0.


`0.8.6`_ - 2025-10-20
---------------------

Changed
~~~~~~~

- Removed the SOFA files from the pypi source distribution to avoid going over
  the 100MB file size limit.

`0.8.5`_ - 2025-10-20
---------------------

Changed
~~~~~~~

- Drops support for python 3.8.
- Adds support for python 3.13 and 3.14.

Bugfix
~~~~~~

- Fixes broken links for the Dirpat database SOFA files (issue #409).

`0.8.4`_ - 2025-05-19
---------------------

Bugfix
~~~~~~

- Fixes issue #398: When using measured directivities, the global delay for the
  fractional delays was applied twice. The fix makes sure the delay is applied
  only once.

`0.8.3`_ - 2024-12-08
---------------------

Bugfix
~~~~~~

- Fixes issue #382: When providing a ``MicrophoneArray`` object with
  directivity to ``Room.add_microphone_array``, the directivity was dropped
  from the object.

- Fixes issues #381: When creating a room with from_corners with multi-band
  material, and then making it 3D with ``extrude`` with a single band material
  for the floor and ceiling, an error would occur.
  After the fix, the materials for floor and ceiling are automatically extended
  to multi-band, as expected.

- Fixes issue #380: Caused by the attribute ``cartesian`` of ``GridSphere`` not
  being set properly when the grid is only initialized with a number of points.

- Fixes issue #355: Makes the MicrophoneArray class more bug-proof and adds
  some tests.

`0.8.2`_ - 2024-11-06
---------------------

Changed
~~~~~~~

- Makes the ``pyroomacoustics.utilities.resample`` backend configurable
  to avoid ``soxr`` dependency. The resample backend is configurable to
  ``soxr``, ``samplerate``, if these packages are available, and otherwise
  falls back to ``scipy.signal.resample_poly``.
- Fixes typo in ``materials.json``: ``ceiling_fibre_abosrber -> ceiling_fibre_absorber``.

`0.8.1`_ - 2024-10-30
---------------------

Bugfix
~~~~~~

- Adds the missing ``pyroomacoustics.directivities`` to the package list in ``setup.py``.

`0.8.0`_ - 2024-10-29
---------------------

This new version introduces some major changes. In particular, it introduces
the use of measured microphone and source directivities. This new feature
allows to simulate more accurately real recording equipments. See the
`documentation
<https://pyroomacoustics.readthedocs.io/en/latest/pyroomacoustics.directivities.html>`_
for more details.

Added
~~~~~

- New global parameters to control the octave bands used for simulation.

  - ``octave_bands_base_freq``: the base frequency used for the octave bands (default ``125``),
    note that together with the sampling frequency this will determine the number of sub-bands
    used in simulation.
  - ``octave_bands_n_fft``: lengths of the octave band filters (current is default ``512``
    but will be changed to ``128`` in the next release)
  - ``octave_bands_keep_dc``: extends the lowest band to include the DC offset,
    the current default is ``False`` to match past behavior, but will be changed to
    ``True`` in the next release because the filters have less oscillations this way.

- New parameter ``min_phase`` of class ``Room``. If set to ``True``, the band-pass
  filters are designed as minimum phase filters.

- Simulation with measured directivity responses in SOFA format (limited file types) is
  possible with the image source model.

  - A flexible and extensible  SOFA file reader with optional spherical interpolation.
  - A small database of files is bundled, including the `DIRPAT database
    <https://aes2.org/publications/elibrary-page/?id=19538>`_, collected by
    Manuel Brandner, Matthias Frank, and Daniel Rudrich University of Music and
    Performing Arts Graz, Graz. The file also include two HRTF of the
    `MIT KEMAR dummy head <https://sound.media.mit.edu/resources/KEMAR/README>`_.

- Introduces a new class ``pyroomacoustics.directivities.Rotation3D`` to specify
  the orientation of sources and receivers in 3D.

- Adds `soxr <https://github.com/dofuuz/python-soxr>`_ as a dependency since resampling
  can often be necessary when working with SOFA files.

Changed
~~~~~~~

- In ray tracing, the histograms are now linearly interpolated between
  the bins to obtain smoother RIR
- Changed the API of ``CardioidFamily`` to take a float parameter.
  New class wrappers for ``Cardioid``, ``Hypercardioid``, ``Supercardioid``,
  ``Bidirectional`` and ``Omnidirectional`` are added in the ``directivity``
  sub-module. The enum of type ``DirectivityPattern`` has been removed.

`0.7.7`_ - 2024-09-09
---------------------

Bugfix
~~~~~~

- Fixes a bug when plotting an anechoic room
- Fixes a buggy assert from ``rir_build.cpp``
- Makes the build system consistent for all source files in ``pyroomacoustics/libroom_src``
- Fixes a call to a deprecated function of scipy.integrate in ``pyroomacoustics/denoise/iterative_wiener`` (issue #362)

`0.7.6`_ - 2024-08-05
---------------------

Bugfix
~~~~~~

- Fixes the default value of ``energy_thres`` in ``experimental.rt60`` to match the
  previous behavior of the function (issue #358)
- Further fixes issue with cast reflections delays to float32 in room.py (#353)
  which was not fully fixed by the previous update
- Fixes calls to deprecated API of ``scipy.linalg.eigh``
- Fixes use of deprecated feature of numpy (conversion of singleton array to scalar)

`0.7.5`_ - 2024-06-18
---------------------

Changed
~~~~~~~

- Extra parameter ``energy_thresh`` added to ``pyroomacoustics.experimental.measure_rt60``.
  The energy tail beyond this threshold is discarded which is useful for noisy RIR
  measurements. The default value is 0.95.

Bugfix
~~~~~~

- Fixes a bug in ``beamforming.circular_microphone_array_xyplane`` (#348)
- Fixes a bug in ``room.Room.plot_rir`` where the x-axis would have the wrong
  ticks when called with ``kind="tf"``
- Fixes an issue where the ``visibility`` attribute of the room is not
  set if there are no visible source or image source in the room. (#313)
- Fixes issue with cast reflections delays to float32 in room.py (#353)
- Fixes calls to ``numpy.linalg.solve`` with Numpy 2.0 API

`0.7.4`_ - 2024-04-25
---------------------

Added
~~~~~

- New implementation of fast RIR builder function in the ``libroom`` C++
  extension to replace the current cython code. Advantages are: 1) only one
  compiled extension, 2) multithreading support
- New global parameter ``sinc_lut_granularity`` that controls the number of
  points used in the look-up table for the sinc interpolation. Accessible via
  ``parameters.constants.get``.
- New global parameter  ``num_threads`` that controls the number of threads
  used in multi-threaded code (rir builder only at the moment). The number of
  threads can also be controlled via the environement variable
  ``PRA_NUM_THREADS``
- Adds package build support for Python 3.11 and 3.12. - Adds package build for
  new Apple M1 architecture

Changed
~~~~~~~

- Removed the broken ``get_rir`` method of the class ``SoundSource``
- Removes package build support for Python 3.7 (EOL)

Bugfix
~~~~~~

- Fixes a bug when using randomized image source model with a 2D room (#315) by
  @hrosseel
- Fixes a bug when setting the air absorption coefficients to custom values (#191),
  adds a test, and more details in the doc
- Fixes a bug in the utilities.angle_function in the calculation of the
  colatitude (#329) by @fabiodimarco
- Replaces the crossing-based point-in-polygon algorithm in the C++ code with
  the more robust winding number algorithm (#345)
- Fixes usage of deprecated hann window with new version of scipy in
  `metrics.py` (#344) by @mattpitkin


`0.7.3`_ - 2022-12-05
---------------------

Bugfix
~~~~~~

- Fixes issue #293 due to the C++ method ``Room::next_wall_hit`` not handling
  2D shoebox rooms, which cause a seg fault

`0.7.2`_ - 2022-11-15
---------------------

Added
~~~~~

- Appveyor builds for compiled wheels for win32/win64 x86

Bugfix
~~~~~~

- Fixes missing import statement in room.plot for 3D rooms (PR #286)
- On win64, ``bss.fastmnmf`` would fail due to some singular matrix. 1) protect solve
  with try/except and switch to pseudo-inverse if necessary, 2) change eps 1e-7 -> 1e-6

`0.7.1`_ - 2022-11-11
---------------------

Bugfix
~~~~~~

- Fixed pypi upload for windows wheels

`0.7.0`_ - 2022-11-10
---------------------

Added
~~~~~

- Added the AnechoicRoom class.
- Added FastMNMF2 (Fast Multichannel Nonnegative Matrix Factorization 2) to ``bss`` subpackage.
- Randomized image source method for removing sweeping echoes in shoebox rooms.
- Adds the ``cart2spher`` method in ``pyroomacoustics.doa.utils`` to convert from cartesian
  to spherical coordinates.
- Example `room_complex_wall_materials.py`
- CI for python 3.10

Changed
~~~~~~~

- Cleans up the plot_rir function in Room so that the labels are neater. It
  also adds an extra option ``kind`` that can take values "ir", "tf", or "spec"
  to plot the impulse responses, transfer functions, or spectrograms of the RIR.
- Refactored the implementation of FastMNMF.
- Modified the document of __init__.py in ``doa`` subpackage.
- `End of Python 3.6 support <https://endoflife.date/python>`__.
- Removed the deprecated ``realtime`` sub-module.
- Removed the deprecated functions ``pyroomacoustics.transform.analysis``, ``pyroomacoustics.transform.synthesis``, ``pyroomacoustics.transform.compute_synthesis_window``. They are replaced by the equivalent functions in ``pyroomacoustics.transform.stft`` sub-module.
- The minimum required version of numpy was changed to 1.13.0 (use of ``np.linalg.multi_dot`` in ``doa`` sub-package see #271)

Bugfix
~~~~~~

- Fixed most warnings in the tests
- Fixed bug in ``examples/adaptive_filter_stft_domain.py``

`0.6.0`_ - 2021-11-29
---------------------

Added
~~~~~

- New DOA method: MUSIC with pseudo-spectra normalization. Thanks @4bian!
  Normalizes MUSIC pseudo spectra before averaging across frequency axis.

Bugfix
~~~~~~

- Issue 235: fails when set_ray_tracing is called, but no mic_array is set
- Issue 236: general ISM produces the wrong transmission coefficients
- Removes an unncessery warning for some rooms when ray tracing is not needed

Misc
~~~~

- Unify code format by using Black
- Add code linting in continuous integration
- Drop CI support for python 3.5


`0.5.0`_ - 2021-09-06
---------------------

Added
~~~~~

- Adds tracking of reflection order with respect to x/y/z axis in the shoebox image
  source model engine. The orders are available in `source.orders_xyz` after running
  the image source model
- Support for microphone and source directivites for image source model. Source
  directivities just for shoebox room. Available directivities are frequency-independent
  (cardioid patterns), although the infrastructure is there for frequency-dependent
  directivities: frequency-dependent usage in `Room.compute_rir` and abstract
  `Directivity` class.
- Examples scripts and notebook for directivities.

Bugfix
~~~~~~

- Fix wrong bracketing for negative values in is_inside (ShoeBox)

`0.4.3`_ - 2021-02-18
---------------------

Added
~~~~~

- Support for Python 3.8 and 3.9

Bugfix
~~~~~~

- Fixes typo in a docstring
- Update docs to better reflect actual function parameters
- Fixes the computation of the cost function of SRP-PHAT doa algorithm (bug reported in #PR197)

Changed
~~~~~~~

- Improve the computation of the auxiliary variables in AuxIVA and ILRMA.
  Unnecessary division operations are reduced.

`0.4.2`_ - 2020-09-24
---------------------

Bugfix
~~~~~~

- Fixes the Dockerfile so that we don't have to install the build dependencies manually
- Change the eps for geometry computations from 1e-4 to 1e-5 in ``libroom``

Added
~~~~~

- A specialized ``is_inside`` routine for ``ShoeBox`` rooms

`0.4.1`_ - 2020-07-02
---------------------

Bugfix
~~~~~~

- Issue #162 (crash with max_order>31 on windows), seems fixed by the new C++ simulator
- Test for issue #162 added
- Fix Binder link
- Adds the pyproject.toml file in MANIFEST.in so that it gets picked up for packaging

Added
~~~~~

- Minimal `Dockerfile` example.

`0.4.0`_ - 2020-06-03
---------------------

Improved Simulator with Ray Tracing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Ray Tracing in the libroom module. The function compute_rir() of the Room object in python
  can now be executed using a pure ray tracing approach or a hybrid (ISM + RT) approach.
  That's why this function has now several default arguments to run ray tracing (number
  of rays, scattering coefficient, energy and time thresholds, microphone's radius).
- Bandpass filterbank construction in ``pyroomacoustics.acoustics.bandpass_filterbank``
- Acoustic properties of different materials in ``pyroomacoustics.materials``
- Scattering from the wall is handled via ray tracing method, scattering coefficients are provided
  in ``pyroomacoustics.materials.Material`` objects
- Function ``inverse_sabine`` allows to compute the ``absorption`` and ``max_order`` to use with
  the image source model to achieve a given reverberation time
- The method ``rt60_theory`` in ``pyroomacoustics.room.Room`` allows to compute the theoretical
  RT60 of the room according to Eyring or Sabine formula
- The method ``measure_rt60`` in ``pyroomacoustics.room.Room`` allows to measure the RT60 of
  the simulated RIRs

Changes in the Room Class
~~~~~~~~~~~~~~~~~~~~~~~~~

- Deep refactor of Room class. The constructor arguments have changed
- No more ``sigma2_awgn``, noise is now handled in ``pyroomacoustics.Room.simulate`` method
- The way absorption is handled has changed. The scalar variables
  ``absorption`` are deprecated in favor of ``pyroomacoustics.materials.Material``
- Complete refactor of libroom, the compiled extension module responsible for the
  room simulation, into C++. The bindings to python are now done using pybind11.
- Removes the pure Python room simulator as it was really slow
- ``pyroomacoustics.transform.analysis``, ``pyroomacoustics.transform.synthesis``,
  ``pyroomacoustics.transform.compute_synthesis_window``, have been deprecated in favor of
  ``pyroomacoustics.transform.stft.analysis``, ``pyroomacoustics.transform.stft.synthesis``,
  ``pyroomacoustics.transform.stft.compute_synthesis_window``.
- ``pyroomacoustics.Room`` has a new method ``add`` that can be used to add
  either a ``SoundSource``, or a ``MicrophoneArray`` object.  Subsequent calls
  to the method will always add source/microphones. There exists also methods
  ``add_source`` and ``add_microphone`` that can be used to add
  source/microphone via coordinates. The method ``add_microphone_array`` can be
  used to add a ``MicrophoneArray`` object, or a 2D array containing the
  locations of several microphones in its columns.  While the
  ``add_microphone_array`` method used to replace the existing array by the
  argument, the new behavior is to add in addition to other microphones already
  present.

Bugfix
~~~~~~

- From Issue #150, increase max iterations to check if point is inside room
- Issues #117 #163, adds project file `pyproject.toml` so that pip can know which dependencies are necessary for setup
- Fixed some bugs in the documentation
- Fixed normalization part in FastMNMF

Added
~~~~~~~

- Added `room_isinside_max_iter` in `parameters.py`
- Default set to 20 rather than 5 as it was in `pyroomacoustics.room.Room.isinside`
- Added Binder link in the README for online interactive demo

Changed
~~~~~~~

- Changed while loop to iterate up to `room_isinside_max_iter` in `pyroomacoustics.room.Room.isinside`
- Changed initialization of FastMNMF to accelerate convergence
- Fixed bug in doa/tops (float -> integer division)
- Added vectorised functions in MUSIC
- Use the vectorised functions in _process of MUSIC


`0.3.1`_ - 2019-11-06
---------------------

Bugfix
~~~~~~

- Fixed a non-unicode character in ``pyroomacoustics.experimental.rt60`` breaking
  the tests

`0.3.0`_ - 2019-11-06
---------------------

Added
~~~~~

- The routine ``pyroomacoustics.experimental.measure_rt60`` to automatically
  measure the reverberation time of impulse responses. This is useful for
  measured and simulated responses.

Bugfix
~~~~~~

- Fixed docstring and an argument of `pyroomacoustics.bss.ilrma`

`0.2.0`_ - 2019-09-04
---------------------

Added
~~~~~

- Added FastMNMF (Fast Multichannel Nonnegative Matrix Factorization) to ``bss`` subpackage.
- Griffin-Lim algorithm for phase reconstruction from STFT magnitude measurements.

Changed
~~~~~~~

- Removed the supperfluous warnings in `pyroomacoustics.transform.stft`.
- Add option in `pyroomacoustics.room.Room.plot_rir` to set pair of channels
  to plot; useful when there's too many impulse responses.
- Add some window functions in `windows.py` and rearranged it in alphabetical order
- Fixed various warnings in tests.
- Faster implementation of AuxIVA that also includes OverIVA (more mics than sources).
  It also comes with a slightly changed API, Laplace and time-varying Gauss statistical
  models, and two possible initialization schemes.
- Faster implementation of ILRMA.
- SparseAuxIVA has slightly changed API, ``f_contrast`` has been replaced by ``model``
  keyword argument.

Bugfix
~~~~~~

- Set ``rcond=None`` in all calls to ``numpy.linalg.lstsq`` to remove a ``FutureWarning``
- Add a lower bound to activations in ``pyroomacoustics.bss.auxiva`` to avoid
  underflow and divide by zero.
- Fixed a memory leak in the C engine for polyhedral room (issue #116).
- Fixed problem caused by dependency of setup.py on Cython (Issue #117)

`0.1.23`_ - 2019-04-17
----------------------

Bugfix
~~~~~~

- Expose ``mu`` parameter for ``adaptive.subband_lms.SubbandLMS``.
- Add SSL context to ``download_uncompress`` and unit test; error for Python 2.7.


`0.1.22`_ - 2019-04-11
----------------------

Added
~~~~~
- Added "precision" parameter to "stft" class to choose between 'single' (float32/complex64) or 'double'
  (float64/complex128) for processing precision.
- Unified unit test file for frequency-domain souce separation methods.
- New algorithm for blind source separation (BSS): Sparse Independent Vector Analysis (SparseAuxIVA).

Changed
~~~~~~~

- Few README improvements

Bugfix
~~~~~~

- Remove ``np.squeeze`` in STFT as it caused errors when an axis that shouldn't
  be squeezed was equal to 1.
- ``Beamformer.process`` was using old (non-existent) STFT function. Changed to
  using one-shot function from ``transform`` module.
- Fixed a bug in ``utilities.fractional_delay_filter_bank`` that would cause the
  function to crash on some inputs (`issue #87 <https://github.com/LCAV/pyroomacoustics/issues/87>`__).


`0.1.21`_ - 2018-12-20
----------------------

Added
~~~~~

- Adds several options to ``pyroomacoustics.room.Room.simulate`` to finely
  control the SNR of the microphone signals and also return the microphone
  signals with individual sources, prior to mix (useful for BSS evaluation)
- Add subspace denoising approach in ``pyroomacoustics.denoise.subspace``.
- Add iterative Wiener filtering approach for single channel denoising in
  ``pyroomacoustics.denoise.iterative_wiener``.


Changed
~~~~~~~

- Add build instructions for python 3.7 and wheels for Mac OS X in the
  continuous integration (Travis and Appveyor)
- Limits imports of matplotlib to within plotting functions so that the
  matplotlib backend can still be changed, even after importing pyroomacoustics
- Better Vectorization of the computations in ``pyroomacoustics.bss.auxiva``

Bugfix
~~~~~~

- Corrects a bug that causes different behavior whether sources are provided to the constructor of ``Room`` or to the ``add_source`` method
- Corrects a typo in ``pyroomacoustics.SoundSource.add_signal``
- Corrects a bug in the update of the demixing matrix in ``pyroomacoustics.bss.auxiva``
- Corrects invalid memory access in the ``pyroomacoustics.build_rir`` cython accelerator
  and adds a unit test that checks the cython code output is correct
- Fix bad handling of 1D `b` vectors in ```pyroomacoustics.levinson``.

`0.1.20`_ - 2018-10-04
----------------------

Added
~~~~~

- STFT tutorial and demo notebook.
- New algorithm for blind source separation (BSS): Independent Low-Rank Matrix Analysis (ILRMA)

Changed
~~~~~~~

- Matplotlib is not a hard requirement anymore. When matplotlib is not
  installed, only a warning is issued on plotting commands. This is useful
  to run pyroomacoustics on headless servers that might not have matplotlib
  installed
- Removed dependencies on ``joblib`` and ``requests`` packages
- Apply ``matplotlib.pyplot.tight_layout`` in ``pyroomacoustics.Room.plot_rir``

Bugfix
~~~~~~

- Monaural signals are now properly handled in one-shot stft/istft
- Corrected check of size of absorption coefficients list in ``Room.from_corners``

`0.1.19`_ - 2018-09-24
----------------------

Added
~~~~~

- Added noise reduction sub-package ``denoise`` with spectral subtraction
  class and example.
- Renamed ``realtime`` to ``transform`` and added deprecation warning.
- Added a cython function to efficiently compute the fractional delays in the room
  impulse response from time delays and attenuations
- `notebooks` folder.
- Demo IPython notebook (with WAV files) of several features of the package.
- Wrapper for Google's Speech Command Dataset and an example usage script in ``examples``.
- Lots of new features in the ``pyroomacoustics.realtime`` subpackage

  * The ``STFT`` class can now be used both for frame-by-frame processing
    or for bulk processing
  * The functionality will replace the methods ``pyroomacoustics.stft``,
    ``pyroomacoustics.istft``, ``pyroomacoustics.overlap_add``, etc,
  * The **new** function ``pyroomacoustics.realtime.compute_synthesis_window``
    computes the optimal synthesis window given an analysis window and
    the frame shift
  * Extensive tests for the ``pyroomacoustics.realtime`` module
  * Convenience functions ``pyroomacoustics.realtime.analysis`` and
    ``pyroomacoustics.realtime.synthesis`` with an interface similar
    to ``pyroomacoustics.stft`` and ``pyroomacoustics.istft`` (which
    are now deprecated and will disappear soon)
  * The ordering of axis in the output from bulk STFT is now
    ``(n_frames, n_frequencies, n_channels)``
  * Support for Intel's ``mkl_fft`` `package <https://github.com/IntelPython/mkl_fft>`_
  * ``axis`` (along which to perform DFT) and ``bits`` parameters for ``DFT`` class.

Changed
~~~~~~~

- Improved documentation and docstrings
- Using now the built-in RIR generator in `examples/doa_algorithms.py`
- Improved the download/uncompress function for large datasets
- Dusted the code for plotting on the sphere in ``pyroomacoustics.doa.grid.GridSphere``

Deprecation Notice
~~~~~~~~~~~~~~~~~~

- The methods ``pyroomacoustics.stft``, ``pyroomacoustics.istft``,
  ``pyroomacoustics.overlap_add``, etc, are now **deprecated**
  and will be removed in the near future

`0.1.18`_ - 2018-04-24
----------------------

Added
~~~~~

- Added AuxIVA (independent vector analysis) to ``bss`` subpackage.
- Added BSS IVA example

Changed
~~~~~~~

- Moved Trinicon blind source separation algorithm to ``bss`` subpackage.

Bugfix
~~~~~~

- Correct a bug that causes 1st order sources to be generated for `max_order==0`
  in pure python code

`0.1.17`_ - 2018-03-23
----------------------

Bugfix
~~~~~~

- Fixed issue #22 on github. Added INCREF before returning Py_None in C extension.

`0.1.16`_ - 2018-03-06
----------------------

Added
~~~~~

- Base classes for Dataset and Sample in ``pyroomacoustics.datasets``
- Methods to filter datasets according to the metadata of samples
- Deprecation warning for the TimitCorpus interface

Changed
~~~~~~~

- Add list of speakers and sentences from CMU ARCTIC
- CMUArcticDatabase basedir is now the top directory where CMU_ARCTIC database
  should be saved. Not the directory above as it previously was.
- Libroom C extension is now a proper package. It can be imported.
- Libroom C extension now compiles on windows with python>=3.5.


`0.1.15`_ - 2018-02-23
----------------------

Bugfix
~~~~~~

- Added ``pyroomacoustics.datasets`` to list of sub-packages in ``setup.py``


`0.1.14`_ - 2018-02-20
----------------------

Added
~~~~~

-  Changelog
-  CMU ARCTIC corpus wrapper in ``pyroomacoustics.datasets``

Changed
~~~~~~~

-  Moved TIMIT corpus wrapper from ``pyroomacoustics.recognition`` module to sub-package
   ``pyroomacoustics.datasets.timit``


.. _Unreleased: https://github.com/LCAV/pyroomacoustics/compare/v0.11.0...master
.. _0.11.0: https://github.com/LCAV/pyroomacoustics/compare/v0.10.1...v0.11.0
.. _0.10.1: https://github.com/LCAV/pyroomacoustics/compare/v0.10.0...v0.10.1
.. _0.10.0: https://github.com/LCAV/pyroomacoustics/compare/v0.9.0...v0.10.0
.. _0.9.0: https://github.com/LCAV/pyroomacoustics/compare/v0.8.6...v0.9.0
.. _0.8.6: https://github.com/LCAV/pyroomacoustics/compare/v0.8.5...v0.8.6
.. _0.8.5: https://github.com/LCAV/pyroomacoustics/compare/v0.8.4...v0.8.5
.. _0.8.4: https://github.com/LCAV/pyroomacoustics/compare/v0.8.3...v0.8.4
.. _0.8.3: https://github.com/LCAV/pyroomacoustics/compare/v0.8.2...v0.8.3
.. _0.8.2: https://github.com/LCAV/pyroomacoustics/compare/v0.8.1...v0.8.2
.. _0.8.1: https://github.com/LCAV/pyroomacoustics/compare/v0.8.0...v0.8.1
.. _0.8.0: https://github.com/LCAV/pyroomacoustics/compare/v0.7.7...v0.8.0
.. _0.7.7: https://github.com/LCAV/pyroomacoustics/compare/v0.7.6...v0.7.7
.. _0.7.6: https://github.com/LCAV/pyroomacoustics/compare/v0.7.5...v0.7.6
.. _0.7.5: https://github.com/LCAV/pyroomacoustics/compare/v0.7.4...v0.7.5
.. _0.7.4: https://github.com/LCAV/pyroomacoustics/compare/v0.7.3...v0.7.4
.. _0.7.3: https://github.com/LCAV/pyroomacoustics/compare/v0.7.2...v0.7.3
.. _0.7.2: https://github.com/LCAV/pyroomacoustics/compare/v0.7.1...v0.7.2
.. _0.7.1: https://github.com/LCAV/pyroomacoustics/compare/v0.7.0...v0.7.1
.. _0.7.0: https://github.com/LCAV/pyroomacoustics/compare/v0.6.0...v0.7.0
.. _0.6.0: https://github.com/LCAV/pyroomacoustics/compare/v0.5.0...v0.6.0
.. _0.5.0: https://github.com/LCAV/pyroomacoustics/compare/v0.4.3...v0.5.0
.. _0.4.3: https://github.com/LCAV/pyroomacoustics/compare/v0.4.2...v0.4.3
.. _0.4.2: https://github.com/LCAV/pyroomacoustics/compare/v0.4.1...v0.4.2
.. _0.4.1: https://github.com/LCAV/pyroomacoustics/compare/v0.4.0...v0.4.1
.. _0.4.0: https://github.com/LCAV/pyroomacoustics/compare/v0.3.1...v0.4.0
.. _0.3.1: https://github.com/LCAV/pyroomacoustics/compare/v0.3.0...v0.3.1
.. _0.3.0: https://github.com/LCAV/pyroomacoustics/compare/v0.2.0...v0.3.0
.. _0.2.0: https://github.com/LCAV/pyroomacoustics/compare/v0.1.23...v0.2.0
.. _0.1.23: https://github.com/LCAV/pyroomacoustics/compare/v0.1.22...v0.1.23
.. _0.1.22: https://github.com/LCAV/pyroomacoustics/compare/v0.1.21...v0.1.22
.. _0.1.21: https://github.com/LCAV/pyroomacoustics/compare/v0.1.20...v0.1.21
.. _0.1.20: https://github.com/LCAV/pyroomacoustics/compare/v0.1.19...v0.1.20
.. _0.1.19: https://github.com/LCAV/pyroomacoustics/compare/v0.1.18...v0.1.19
.. _0.1.18: https://github.com/LCAV/pyroomacoustics/compare/v0.1.17...v0.1.18
.. _0.1.17: https://github.com/LCAV/pyroomacoustics/compare/v0.1.16...v0.1.17
.. _0.1.16: https://github.com/LCAV/pyroomacoustics/compare/v0.1.15...v0.1.16
.. _0.1.15: https://github.com/LCAV/pyroomacoustics/compare/v0.1.14...v0.1.15
.. _0.1.14: https://github.com/LCAV/pyroomacoustics/compare/v0.1.13...v0.1.14
