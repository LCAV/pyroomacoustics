.. image:: https://github.com/LCAV/pyroomacoustics/raw/master/logo/pyroomacoustics_logo_horizontal.png
   :alt: Pyroomacoustics logo
   :align: left

------------------------------------------------------------------------------

.. image:: https://readthedocs.org/projects/pyroomacoustics/badge/?version=pypi-release
    :target: https://pyroomacoustics.readthedocs.io/en/pypi-release/
    :alt: Documentation Status
.. image:: https://mybinder.org/badge_logo.svg
    :target: https://mybinder.org/v2/gh/LCAV/pyroomacoustics/master?filepath=notebooks%2Fpyroomacoustics_demo.ipynb
    :alt: Test on mybinder
.. image:: https://img.shields.io/discord/829534160812245012?color=%237289DA&label=pyroomacoustics%20Discord&logo=discord&logoColor=white
    :target: https://discord.gg/HQ3evGYk2s
    :alt: Pyroomacoustics discord server

Summary
-------

Pyroomacoustics is a software package aimed at the rapid development
and testing of audio array processing algorithms. The content of the package
can be divided into three main components: 

1. Intuitive Python object-oriented interface to quickly construct different simulation scenarios involving multiple sound sources and microphones in 3D rooms;
2. Fast C++ implementation of the image source model and ray tracing for general polyhedral rooms to efficiently generate room impulse responses and simulate the propagation between sources and receivers;
3. Reference implementations of popular algorithms for STFT, beamforming, direction finding, adaptive filtering, source separation, and single channel denoising.

Together, these components form a package with the potential to speed up the time to market
of new algorithms by significantly reducing the implementation overhead in the
performance evaluation step. Please refer to `this notebook <https://mybinder.org/v2/gh/LCAV/pyroomacoustics/master?filepath=notebooks%2Fpyroomacoustics_demo.ipynb>`_
for a demonstration of the different components of this package.

Room Acoustics Simulation
`````````````````````````

Consider the following scenario.

  Suppose, for example, you wanted to produce a radio crime drama, and it
  so happens that, according to the scriptwriter, the story line absolutely must culminate
  in a satanic mass that quickly degenerates into a violent shootout, all taking place
  right around the altar of the highly reverberant acoustic environment of Oxford's
  Christ Church cathedral. To ensure that it sounds authentic, you asked the Dean of
  Christ Church for permission to record the final scene inside the cathedral, but
  somehow he fails to be convinced of the artistic merit of your production, and declines
  to give you permission. But recorded in a conventional studio, the scene sounds flat.
  So what do you do?

  -- Schnupp, Nelken, and King, *Auditory Neuroscience*, 2010

Faced with this difficult situation, **pyroomacoustics** can save the day by simulating
the environment of the Christ Church cathedral!

At the core of the package is a hybrid room impulse response (RIR) generator combining
the image source model (ISM) and ray tracing, supporting

* Convex and non-convex 3D polyhedral and triangular mesh rooms
* Frequency-dependent wall absorption, scattering, and air absorption
* Analytical and measured (SOFA) source and microphone directivities
* Moving and rotating sources and microphones (continuous VDL Doppler, comb-filter-free dynamic HRTFs, and coarse-anchor dynamic ray tracing)

The core image source model and ray tracing modules are written in C++ for
high performance.

The philosophy of the package is to abstract all necessary elements of
an experiment using an object-oriented programming approach. Each of these elements
is represented using a class and an experiment can be designed by combining
these elements just as one would do in a real experiment.

For example, to simulate a 3D shoebox room with a desired reverberation time,
we first create a ``ShoeBoxGeometry`` with wall absorption computed from
Sabine's formula, then call ``compute_rir()`` with source and microphone
positions to generate the room impulse response, and visualize both the scene
and the impulse response. See the example below to get an idea of what the code
looks like.

The returned ``RIRResult`` also allows one to convolve and render source signals
with optional background noise, effectively simulating the propagation of sound
between sources and microphones. At the input of the microphones, an STFT
(short time Fourier transform) engine allows to quickly process the signals
through array processing algorithms such as beamforming, DOA estimation, or
blind source separation.

Quick Install
-------------

Install the package with pip (pre-built wheels are provided on PyPI for Linux, macOS, and Windows)::

    pip install pyroomacoustics

We have also provided a minimal `Dockerfile` example in order to install and
run the package within a Docker container. Note that you should `increase the memory <https://docs.docker.com/docker-for-mac/#resources>`_
of your containers to 4 GB. Less may also be sufficient, but this is necessary
for building the C++ code extension. You can build the container with::

    docker build -t pyroom_container .

And enter the container with::

    docker run -it pyroom_container:latest /bin/bash

Example
-------

Here is a quick example of how to simulate a 3D shoebox room and visualize the
room geometry along with the resulting room impulse response.

.. code-block:: python

    import matplotlib.pyplot as plt
    import pyroomacoustics as pra

    # Desired reverberation time and room dimensions (in meters)
    rt60 = 0.5
    room_dim = [6.0, 5.0, 3.0]

    # Compute wall absorption and ISM order from Sabine's formula
    e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)

    # Define a 3D shoebox room geometry
    geom = pra.ShoeBoxGeometry(room_dim, materials=pra.Material(e_absorption))

    # Source and microphone 3D coordinates
    source = [1.5, 1.5, 1.5]
    mic = [4.5, 3.5, 1.2]

    # Compute the room impulse response
    result = pra.compute_rir(
        geom,
        fs=16000,
        sources=source,
        mics=mic,
        ism=pra.ISMConfig(max_order=max_order),
    )

    # Plot the room geometry and impulse response
    pra.plot_scene(geom, sources=source, mics=mic)
    pra.plot_rir(result)
    plt.show()

|readme_room| |readme_rir|

.. |readme_room| image:: https://raw.githubusercontent.com/LCAV/pyroomacoustics/master/docs/img/readme_room.png
   :alt: Simulated 3D shoebox room
   :width: 48%

.. |readme_rir| image:: https://raw.githubusercontent.com/LCAV/pyroomacoustics/master/docs/img/readme_rir.png
   :alt: Simulated room impulse response
   :width: 48%

More examples
-------------

A couple of `detailed demos with illustrations <https://github.com/LCAV/pyroomacoustics/tree/master/notebooks>`_ are available.  

A comprehensive set of examples covering most of the functionalities
of the package can be found in the ``examples`` folder of the `GitHub
repository <https://github.com/LCAV/pyroomacoustics/tree/master/examples>`_.

A `video introduction to pyroomacoustics <https://www.youtube.com/watch?v=c3DTtc--_F4>`_.

A `video tutorial series on using pyroomacoustics <https://youtube.com/playlist?list=PL6QnpHKwdPYgxLV_Ijr6K_3Gdyfhk0SHg&si=gsSuUm9Yw2_sjYhr>`_
covering many advanced topics.

Reference Implementations
`````````````````````````

In addition to its core room acoustics simulator, **pyroomacoustics**
also contains a number of reference implementations of popular audio processing
algorithms for

* `Short time Fourier transform <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.transform.stft.html>`_ (block + online)
* `beamforming <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.beamforming.html>`_
* `direction of arrival <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.doa.html>`_ (DOA) finding
* `adaptive filtering <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.adaptive.html>`_ (NLMS, RLS)
* `blind source separation <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.bss.html>`_ (AuxIVA, Trinicon, ILRMA, SparseAuxIVA, FastMNMF, FastMNMF2)
* `single channel denoising <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.denoise.html>`_ (Spectral Subtraction, Subspace, Iterative Wiener)

We use an object-oriented approach to abstract the details of
specific algorithms, making them easy to compare. Each algorithm can be tuned through optional parameters. We have tried to
pre-set values for the tuning parameters so that a run with the default values
will in general produce reasonable results.

Datasets
````````
In an effort to simplify the use of datasets, we provide a few wrappers that
allow to quickly load and sort through some popular speech corpora and directivity databases. At the
moment we support the following.

* `CMU ARCTIC <http://www.festvox.org/cmu_arctic/>`_
* `TIMIT <https://catalog.ldc.upenn.edu/ldc93s1>`_
* `Google Speech Commands Dataset <https://research.googleblog.com/2017/08/launching-speech-commands-dataset.html>`_
* `SOFA directivity database <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.datasets.sofa.html>`_

For more details, see the `doc <https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.datasets.html>`_.

Dependencies
------------

**pyroomacoustics** requires Python >= 3.10 (the last version supporting Python 2.7
is ``0.4.3``). Pre-built wheels are published on PyPI for Linux (``x86_64`` and
``aarch64``), macOS (``universal2``), and Windows (``AMD64``).

The core runtime dependencies are::

    numpy>=1.21
    scipy>=1.7

Optional dependencies enable additional features and examples::

    matplotlib   # to plot rooms, impulse responses, and spectra
    python-sofa  # to load measured directivities and HRTFs in SOFA format
    soxr         # for fast, high-quality signal resampling
    samplerate   # alternative resampling backend
    sounddevice  # to play audio samples
    mir_eval     # to evaluate performance of source separation in examples

The ``requirements.txt`` file lists the packages needed to run the scripts in
the ``examples`` folder.

When building from source, a C/C++ compiler (GCC, Clang, or MSVC), ``cmake``,
and ``Cython`` are required to compile the C++ ``libroom`` extension (via the
bundled ``pybind11`` submodule) and the ``build_rir`` Cython extension. Clone
with submodules enabled::

    git clone --recursive https://github.com/LCAV/pyroomacoustics.git

Authors
-------

* Robin Scheibler
* Ivan Dokmanić
* Sidney Barthe
* Eric Bezzam
* Hanjie Pan

See also the full list of `GitHub contributors
<https://github.com/LCAV/pyroomacoustics/graphs/contributors>`_.

How to contribute
-----------------

If you would like to contribute, please clone the
`repository <https://github.com/LCAV/pyroomacoustics>`_ and send a pull request.

For more details, see our `CONTRIBUTING
<https://pyroomacoustics.readthedocs.io/en/pypi-release/contributing.html>`_
page.

Academic publications
---------------------

This package was developed to support academic publications. The package
contains implementations for DOA algorithms and acoustic beamformers introduced
in the following papers.

* H\. Pan, R. Scheibler, I. Dokmanic, E. Bezzam and M. Vetterli. *FRIDA: FRI-based DOA estimation for arbitrary array layout*, ICASSP 2017, New Orleans, USA, 2017.
* I\. Dokmanić, R. Scheibler and M. Vetterli. *Raking the Cocktail Party*, in IEEE Journal of Selected Topics in Signal Processing, vol. 9, num. 5, p. 825 - 836, 2015.
* R\. Scheibler, I. Dokmanić and M. Vetterli. *Raking Echoes in the Time Domain*, ICASSP 2015, Brisbane, Australia, 2015.

If you use this package in your own research, please cite `our paper describing it <https://arxiv.org/abs/1710.04196>`_.


  R\. Scheibler, E. Bezzam, I. Dokmanić, *Pyroomacoustics: A Python package for audio room simulations and array processing algorithms*, Proc. IEEE ICASSP, Calgary, CA, 2018.

License
-------

::

  Copyright (c) 2014-2017 EPFL-LCAV
  Copyright (c) 2018-2026 Robin Scheibler and pyroomacoustics contributors

  Permission is hereby granted, free of charge, to any person obtaining a copy of
  this software and associated documentation files (the "Software"), to deal in
  the Software without restriction, including without limitation the rights to
  use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
  of the Software, and to permit persons to whom the Software is furnished to do
  so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.

