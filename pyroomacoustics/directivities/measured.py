# Some classes to apply rotate objects or indicate directions in 3D space.
# Copyright (C) 2022-2024  Prerak Srivastava, Robin Scheibler
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# You should have received a copy of the MIT License along with this program. If
# not, see <https://opensource.org/licenses/MIT>.
r"""
Source and microphone directivities can be measured in an anechoic chamber.
Such measurements result in a collection of impulse responses or transfer functions
each associated with a specific source and receiver (i.e., microphone) location.
The `SOFA file format <https://www.sofaconventions.org>`_ has been proposed
as a standard for the storage of such measurements.

This sub-module offers a way to read such measurements from (SOFA) files and
use the measurement to obtain a more faithful simulation.

The workhorse of this module is the class :py:class:`MeasuredDirectivityFile`
which reads the content of a file and standardize the data for futher use.
A single SOFA file can contain multiple measurements (for example corresponding
to different devices). The class provies a method to retrieve measurements
from individual sources and turn them into a py:class:`MeasuredDirectivity` object
that can be used to create a py:class:`pyroomacoustics.MicrophoneArray` object
with this directivity.

Such measurements do not provide impulse responses for every possible impinging
direction. Instead, during simulation the impulse response closest to the
desired direction is used instead. To avoid sharp transitions, the py:class:`MeasuredDirectivityFile`
provides an interpolation method in the spherical harmonics domain.
This can be activated by providing an order for the interpolation, e.g, `interp_order=12`.

Here is an example of loading a head-related transfer function and load
the directivities for left and right ears of a dummy head HRTF.

.. code-block:: python

    from pyroomacoustics.directivities import MeasuredDirectivityFile, Rotation3D

    # the file reader object reads the file and optionally performs interpolation
    # if the file contains multiple directivities, they are all read
    hrtf = MeasuredDirectivityFile(
        path="mit_kemar_normal_pinna.sofa",  # SOFA file is in the database
        fs=fs,
        interp_order=12,
        interp_n_points=1000,
    )

    # orientations can be provided as rotation matrices
    orientation = Rotation3D([colatitude_deg, azimuth_deg], "yz", degrees=True)

    # we can then choose which directivities we want from the file
    dir_left = hrtf.get_mic_directivity("left", orientation=orientation)
    dir_right = hrtf.get_mic_directivity("right", orientation=orientation)

"""

import threading
from pathlib import Path

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import SphericalVoronoi, cKDTree

from .. import random
from ..acoustics import AntoniOctaveFilterBank
from ..datasets import SOFADatabase
from ..directivities.integration import spherical_integral
from ..doa import Grid, GridSphere, cart2spher, fibonacci_spherical_sampling, spher2cart
from ..parameters import constants
from ..utilities import requires_matplotlib
from .base import Directivity
from .direction import Rotation3D
from .integration import robust_spherical_voronoi_areas
from .interp import spherical_interpolation
from .sofa import open_sofa_file


class MeasuredDirectivityEnergyDistribution(random.distributions.Distribution):
    """
    This object draws samples from the distribution defined by the energy
    of the measured directional response object.

    Parameters
    ----------
    kdtree: array_like
        A kd-tree for the measurement points in cartesian coordinates.
    energy: array_like
        The energy measured at each measurement point.
    areas: array_like
        The areas of the spherical voronoi of the kd-tree.
        If not provided, they are computed.
    orientation: Rotation3D, optional
        If provided, ``kdtree`` is assumed to be in the local (unrotated) frame
        and world-frame query vectors are rotated into the local frame via
        ``orientation`` before querying ``kdtree``.
    """

    def __init__(self, kdtree, energy, areas=None, orientation=None):
        super().__init__(kdtree.m)
        self._kdtree = kdtree
        self._orientation = orientation
        self._energy = energy / energy.max()

        self._sampler = random.sampler.RejectionSampler(
            desired_func=self._pattern,
            proposal_dist=random.distributions.UnnormalizedUniformSpherical(self.dim),
            scale=1.0,
        )

        # The normalizing constant of the pdf is computed by spherical integration.
        if areas is None:
            areas = robust_spherical_voronoi_areas(kdtree.data)
        self._normalizing_constant = np.sum(areas * self._energy)

    def _pattern(self, x):
        if self._orientation is not None:
            x = np.asarray(x, dtype=np.float64) @ self._orientation._rot_matrix
        _, index = self._kdtree.query(x)
        return self._energy[index]

    def pdf(self, x):
        return self._pattern(x) / self._normalizing_constant

    def sample(self, size=None, rng=None):
        return self._sampler(size=size, rng=rng)


class MeasuredDirectivity(Directivity):
    """
    A class to store directivity patterns obtained by measurements.

    The underlying spherical KD-tree is built in the unrotated local frame and
    can be shared across rotated orientations of the same measurement grid;
    query directions are rotated into the local frame on lookup.

    Parameters
    ----------
    orientation: Rotation3D
        A rotation to apply to the pattern
    grid: doa.Grid
        The grid of unit vectors where the measurements were taken
    impulse_responses: np.ndarray, (n_grid, n_ir)
        The impulse responses corresponding to the grid points
    fs: int
        The sampling frequency of the impulse responses
    """

    def __init__(
        self,
        orientation,
        grid,
        impulse_responses,
        fs,
        *,
        _local_kdtree=None,
        _areas_cache=None,
        _band_energy_cache=None,
        _cache_lock=None,
    ):
        if not isinstance(orientation, Rotation3D):
            raise ValueError("Orientation must be a Rotation3D object")

        if not isinstance(grid, Grid):
            raise ValueError("Grid must be a Grid object")

        self._original_grid = grid
        self._local_dirs = np.ascontiguousarray(grid.cartesian.T, dtype=np.float64)
        self._irs = impulse_responses
        self.fs = fs

        # Share head-local KD-tree when provided by MeasuredDirectivityFile.
        self._local_kdtree = (
            _local_kdtree if _local_kdtree is not None else cKDTree(self._local_dirs)
        )
        self._areas_cache = _areas_cache
        self._band_energy_cache = _band_energy_cache
        self._cache_lock = _cache_lock if _cache_lock is not None else threading.Lock()
        self._band_energies = None

        self._orientation = orientation
        self._grid_cache = None
        self._kdtree_cache = None
        self._energy_distribution_cache = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache_lock"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()

    @property
    def is_impulse_response(self):
        return True

    @property
    def filter_len_ir(self):
        """Length of the impulse response in samples"""
        return self._irs.shape[-1]

    @property
    def n_directions(self):
        """Number of measured directions in the underlying grid."""
        return int(self._local_dirs.shape[0])

    @property
    def _grid(self):
        if self._grid_cache is None:
            self._grid_cache = GridSphere(
                cartesian_points=self._orientation.rotate(self._original_grid.cartesian)
            )
        return self._grid_cache

    @property
    def _kdtree(self):
        if self._kdtree_cache is None:
            self._kdtree_cache = cKDTree(self.get_direction_vectors())
        return self._kdtree_cache

    def get_direction_vectors(self):
        """
        Get the direction vectors of the measurements.

        Returns
        -------
        A (n_directions, 3) numpy ndarray of unit vectors.
        """
        return self._local_dirs @ self._orientation._rot_matrix.T

    def _query_world_directions(self, directions):
        """Rotate world-frame Cartesian directions into local frame and query KD-tree."""
        dirs = np.asarray(directions, dtype=np.float64)
        local_dirs = dirs @ self._orientation._rot_matrix
        _, index = self._local_kdtree.query(local_dirs)
        return index

    def _compute_band_energies(self):
        # Use an energy preserving octave band to compute the per octave
        # band energy of the impulse responses (computed lazily on demand,
        # e.g. for source ray sampling, and cached per SOFA measurement).
        base_freq = constants.get("octave_bands_base_freq")
        n_fft = constants.get("octave_bands_n_fft")
        cache_key = (base_freq, n_fft)

        if (
            self._band_energies is not None
            and self._band_energies["cache_key"] == cache_key
        ):
            return self._band_energies

        with self._cache_lock:
            if (
                self._band_energies is not None
                and self._band_energies["cache_key"] == cache_key
            ):
                return self._band_energies

            if (
                self._band_energy_cache is not None
                and cache_key in self._band_energy_cache
            ):
                self._band_energies = self._band_energy_cache[cache_key]
                return self._band_energies

            octave_bands = AntoniOctaveFilterBank(
                base_frequency=base_freq,
                fs=self.fs,
                n_fft=n_fft,
            )

            # Energies per direction and octave band, shape == (n_grid, n_bands).
            # Normalized per bandwidth and area.
            if self._areas_cache is not None and "areas" in self._areas_cache:
                areas = self._areas_cache["areas"]
            else:
                areas = np.asarray(
                    robust_spherical_voronoi_areas(self._local_dirs), dtype=np.float64
                ).copy()
                areas.setflags(write=False)
                if self._areas_cache is not None:
                    self._areas_cache["areas"] = areas

            norm = octave_bands.get_bw() / np.sum(octave_bands.get_bw())
            energies = np.asarray(
                octave_bands.energy(self._irs) / norm, dtype=np.float64
            )

            # The total energy per direction over all bands.
            energy_per_direction = energies.sum(axis=-1)

            # We need to normalize by the total band energy because the rays are drawn
            # over all the bands together.
            total_energy = float(np.sum(energies * areas[:, None]))

            # Ray energies to use with the deterministic sampler.
            energies_coeff_deterministic = energies

            # Ray energies to use with the random sampler.
            e_norm = (energy_per_direction / total_energy)[:, None]
            energies_coeff_random = energies / e_norm

            for arr in (
                energies,
                energy_per_direction,
                energies_coeff_random,
            ):
                arr.setflags(write=False)

            data = {
                "cache_key": cache_key,
                "areas": areas,
                "energies": energies,
                "energy_per_direction": energy_per_direction,
                "total_energy": total_energy,
                "energies_coeff_deterministic": energies_coeff_deterministic,
                "energies_coeff_random": energies_coeff_random,
            }
            self._band_energies = data
            if self._band_energy_cache is not None:
                self._band_energy_cache[cache_key] = data
            return data

    @property
    def areas(self):
        return self._compute_band_energies()["areas"]

    @property
    def energies(self):
        return self._compute_band_energies()["energies"]

    @property
    def energy_per_direction(self):
        return self._compute_band_energies()["energy_per_direction"]

    @property
    def total_energy(self):
        return self._compute_band_energies()["total_energy"]

    @property
    def energies_coeff_deterministic(self):
        return self._compute_band_energies()["energies_coeff_deterministic"]

    @property
    def energies_coeff_random(self):
        return self._compute_band_energies()["energies_coeff_random"]

    @property
    def energy_distribution(self):
        data = self._compute_band_energies()
        cache_key = data["cache_key"]
        cached = self._energy_distribution_cache
        if cached is None or cached[0] != cache_key:
            dist = MeasuredDirectivityEnergyDistribution(
                self._local_kdtree,
                data["energy_per_direction"],
                areas=data["areas"],
                orientation=self._orientation,
            )
            self._energy_distribution_cache = (cache_key, dist)
            return dist
        return cached[1]

    def set_orientation(self, orientation):
        """
        Set orientation of directivity pattern.

        Parameters
        ----------
        orientation : Rotation3D
            New direction for the directivity pattern.
        """
        if not isinstance(orientation, Rotation3D):
            raise ValueError("Orientation must be a Rotation3D object")

        self._orientation = orientation
        self._grid_cache = None
        self._kdtree_cache = None
        self._energy_distribution_cache = None

    def get_response_cartesian(self, directions, magnitude=False):
        """
        Get response for provided direction cartesian vectors.

        Parameters
        ----------
        cartesian: np.ndarray, (n_points, 3)
            The direction of the desired responses
        magnitude: bool
            Ignored

        Returns
        -------
        resp : :py:class:`~numpy.ndarray`
            Response at provided directions.
        """
        index = self._query_world_directions(directions)
        return self._irs[index, :]

    def get_response(self, azimuth, colatitude=None, magnitude=False, degrees=True):
        """
        Get response for provided angles.

        Parameters
        ----------
        azimuth: np.ndarray, (n_points,)
            The azimuth of the desired responses
        colatitude: np.ndarray, (n_points,)
            The colatitude of the desired responses
        magnitude: bool
            Ignored
        degrees: bool
            If ``True``, indicates that azimuth and colatitude are provided in degrees
        """
        if degrees:
            azimuth = np.radians(azimuth)
            colatitude = np.radians(colatitude)

        cart = spher2cart(azimuth, colatitude)

        return self.get_response_cartesian(cart.T)

    def sample_rays(self, n_rays, rng=None):
        if rng is None:
            rays = fibonacci_spherical_sampling(n_points=n_rays).T
            energies_coeff = self.energies_coeff_deterministic
        else:
            rays = self.energy_distribution.sample(size=n_rays, rng=rng)
            energies_coeff = self.energies_coeff_random / (4.0 * np.pi)

        index = self._query_world_directions(rays)
        energies = energies_coeff[index, :]
        return rays, energies

    @requires_matplotlib
    def plot(self, freq_bin=0, n_grid=100, ax=None, depth=False, offset=None):
        """
        Plot the directivity pattern at a given frequency.

        Parameters
        ----------
        freq_bin: int or float
            The frequency bin to plot if an int. Normalized frequency ``freq_hz / fs``
            if a float.
        n_grid: int
            The number of points to use for the interpolation grid
        ax: matplotlib.axes.Axes, optional
            The axes to plot on. If not provided, a new figure is created
        depth: bool
            If ``True``, directive response is both depicted by color and depth
            of the surface. If ``False``, then only the color map denotes the
            intensity. (default ``False``)
        offset: float
            An offset to apply to the directivity pattern

        Returns
        -------
        ax: matplotlib.axes.Axes
            The axes on which the directivity is plotted
        """
        import matplotlib.pyplot as plt

        if isinstance(freq_bin, float):
            n_fft = self._irs.shape[-1]
            freq_bin = int(freq_bin * n_fft)
        elif not isinstance(freq_bin, int):
            raise TypeError(
                f"freq_bin should be of type int or float (got {type(freq_bin)})."
            )

        cart = self.get_direction_vectors()
        length = np.abs(np.fft.rfft(self._irs, axis=-1)[:, freq_bin])

        # regrid the data on a 2D grid
        AZ, COL = np.meshgrid(
            np.linspace(0, 2 * np.pi, n_grid), np.linspace(0, np.pi, n_grid // 2)
        )
        # multiply by 0.99 to make sure the interpolation grid is inside the convex hull
        # of the original points, otherwise griddata returns NaN
        shrink_factor = 0.99
        while True:
            X = np.cos(AZ) * np.sin(COL) * shrink_factor
            Y = np.sin(AZ) * np.sin(COL) * shrink_factor
            Z = np.cos(COL) * shrink_factor
            grid = np.column_stack((X.flatten(), Y.flatten(), Z.flatten()))
            interp_len = griddata(cart, length, grid, method="linear")
            V = interp_len.reshape((n_grid // 2, n_grid))

            # there may be some nan
            if np.any(np.isnan(V)):
                shrink_factor *= 0.99
            else:
                break

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1, projection="3d")

        # Colour the plotted surface according to the sign of Y.
        cmap = plt.cm.ScalarMappable(cmap=plt.get_cmap("coolwarm"))
        cmap.set_clim(0, V.max())

        if depth:
            X *= V
            Y *= V
            Z *= V

        _ = ax.plot_surface(
            X, Y, Z, facecolors=cmap.to_rgba(V), linewidth=0, antialiased=False
        )

        return ax

    def _get_freq_bin_index(self, freq_bin):
        """
        Convert the ``freq_bin`` argument of the plotting methods to a bin index
        of the one-sided spectrum of the impulse responses.
        """
        n_fft = self._irs.shape[-1]
        n_bins = n_fft // 2 + 1

        if freq_bin is None:
            # closest bin to 1 kHz, or the last bin if 1 kHz is above Nyquist
            freq_bin = min(int(round(1000.0 / self.fs * n_fft)), n_bins - 1)
        elif isinstance(freq_bin, (float, np.floating)):
            if not np.isfinite(freq_bin) or freq_bin < 0:
                raise ValueError(
                    f"freq_bin should be a finite value in [0, 0.5] (got {freq_bin})."
                )
            freq_bin = int(freq_bin * n_fft)
        elif isinstance(freq_bin, (int, np.integer)) and not isinstance(
            freq_bin, (bool, np.bool_)
        ):
            freq_bin = int(freq_bin)
        else:
            raise TypeError(
                f"freq_bin should be of type int or float (got {type(freq_bin)})."
            )

        if not (0 <= freq_bin < n_bins):
            raise ValueError(
                f"freq_bin should be in the range [0, {n_bins}) (got {freq_bin})."
            )

        return freq_bin

    @requires_matplotlib
    def plot_response(
        self,
        azimuth,
        colatitude=None,
        degrees=True,
        ax=None,
        offset=None,
        freq_bin=None,
    ):
        """
        Plot the magnitude of the directivity response at specified angles.

        This is the counterpart of the method of the same name of the analytic
        directivities, used by :py:meth:`pyroomacoustics.Room.plot`. The
        measured response depends on frequency, so the magnitude is drawn at a
        single frequency bin of the spectrum of the impulse responses. It is
        normalized by its maximum over all measured directions, so that the
        drawn pattern peaks at one, as the analytic patterns do. For each
        requested angle, the closest measured direction is used, as in
        :py:meth:`get_response`.

        Parameters
        ----------
        azimuth : array_like
            Azimuth values for plotting.
        colatitude : array_like, optional
            Colatitude values for plotting. If not provided, 2D plot.
        degrees : bool
            Whether provided values are in degrees (True) or radians (False).
        ax : axes object
        offset : list
            3-D coordinates of the point where the response needs to be plotted.
        freq_bin : int or float, optional
            The frequency bin to plot if an int. Normalized frequency
            ``freq_hz / fs`` if a float. By default, the bin closest to 1 kHz
            is drawn. Note that :py:meth:`plot` defaults to bin 0 instead, so
            the two methods do not draw the same frequency unless ``freq_bin``
            is given.

        Returns
        -------
        ax : :py:class:`~matplotlib.axes.Axes`
        """
        import matplotlib.pyplot as plt

        freq_bin = self._get_freq_bin_index(freq_bin)

        # magnitude at the chosen bin for every measured direction
        magnitude = np.abs(np.fft.rfft(self._irs, axis=-1)[:, freq_bin])
        if magnitude.max() > 0:
            magnitude = magnitude / magnitude.max()

        if offset is not None:
            x_offset = offset[0]
            y_offset = offset[1]
        else:
            x_offset = 0
            y_offset = 0

        if degrees:
            azimuth = np.radians(azimuth)

        if colatitude is not None:
            if degrees:
                colatitude = np.radians(colatitude)

            if ax is None:
                fig = plt.figure()
                ax = fig.add_subplot(1, 1, 1, projection="3d")

            if offset is not None:
                z_offset = offset[2]
            else:
                z_offset = 0

            # look up the closest measured direction for every point of the grid
            AZI, COL = np.meshgrid(azimuth, colatitude)
            cart = spher2cart(AZI.flatten(), COL.flatten())
            index = self._query_world_directions(cart.T)
            RESP = magnitude[index].reshape(AZI.shape)

            # create surface plot, need cartesian coordinates
            X = RESP * np.sin(COL) * np.cos(AZI) + x_offset
            Y = RESP * np.sin(COL) * np.sin(AZI) + y_offset
            Z = RESP * np.cos(COL) + z_offset

            ax.plot_surface(X, Y, Z)

            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")

        else:
            if ax is None:
                fig = plt.figure()
                ax = plt.subplot(111)

            # response in the horizontal plane
            cart = spher2cart(azimuth)
            index = self._query_world_directions(cart.T)
            RESP = magnitude[index]

            X = RESP * np.cos(azimuth) + x_offset
            Y = RESP * np.sin(azimuth) + y_offset
            ax.plot(X, Y)

        return ax


class MeasuredDirectivityFile:
    """
    This class reads measured directivities from a
    `SOFA`_ format file.
    Optionally, it can perform interpolation of the impulse responses onto a finer grid.
    The interpolation is done in the spherical harmonics domain.


    Parameters
    --------------
    path : (string)
        Path towards the specific DIRPAT file
    fs: (int)
        The desired sampling frequency. If the impulse responses were stored at
        a different sampling frequency, they are resampled at ``fs``.
    interp_order: (int)
        The order of spherical harmonics to use for interpolation.
        If ``None`` interpolation is not used.
    interp_n_points: (int)
        Number of points for the interpolation grid. The interpolation grid is a
        Fibonnaci pseudo-uniform sampling of the sphere.
    file_reader_callback: (callable)
        A callback function that reads the SOFA file and returns the impulse responses
        The signature should be the same as the function `open_sofa_file`
    mic_labels: (list of strings)
        List of labels for the microphones. If not provided, the labels are simply the
        indices of the microphones in the array
    source_labels: (list of strings)
        List of labels for the sources. If not provided, the labels are simply the
        indices of the measurements in the array
    """

    def __init__(
        self,
        path,
        fs=None,
        interp_order=None,
        interp_n_points=1000,
        file_reader_callback=None,
        mic_labels=None,
        source_labels=None,
    ):
        self.path = Path(path)

        if file_reader_callback is None:
            # default reader is for SOFA files
            file_reader_callback = open_sofa_file

        (
            self.impulse_responses,  # (n_sources, n_mics, taps)
            self.fs,
            self.source_locs,  # (3, n_sources), spherical coordinates
            self.mic_locs,  # (3, n_mics), cartesian coordinates
            src_labels_file,
            mic_labels_file,
        ) = file_reader_callback(
            path=self.path,
            fs=fs,
        )

        if mic_labels is None:
            self.mic_labels = mic_labels_file
        else:
            if len(mic_labels) != self.mic_locs.shape[1]:
                raise ValueError(
                    f"Number of labels provided ({len(mic_labels)}) does not match the "
                    f"number of microphones ({self.mic_locs.shape[1]})"
                )
            self.mic_labels = mic_labels

        if source_labels is None:
            self.source_labels = src_labels_file
        else:
            if len(source_labels) != self.source_locs.shape[1]:
                raise ValueError(
                    f"Number of labels provided ({len(source_labels)}) does not match "
                    f"the number of sources ({self.source_locs.shape[1]})"
                )
            self.source_labels = source_labels

        self.interp_order = interp_order
        self.interp_n_points = interp_n_points

        self._ir_interp_cache = {}
        self._src_grid_cache = None
        self._mic_grid_cache = None
        self._local_kdtree_cache = {}
        self._areas_cache = {}
        self._band_energy_cache = {}
        self._cache_lock = threading.Lock()
        if interp_order is not None:
            self.interp_grid = GridSphere(
                cartesian_points=fibonacci_spherical_sampling(n_points=interp_n_points)
            )
        else:
            self.interp_grid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache_lock"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()

    def _get_shared_grid_caches(self, grid_key, grid):
        with self._cache_lock:
            kdtree = self._local_kdtree_cache.get(grid_key)
            if kdtree is None:
                kdtree = cKDTree(
                    np.ascontiguousarray(grid.cartesian.T, dtype=np.float64)
                )
                self._local_kdtree_cache[grid_key] = kdtree
            areas_cache = self._areas_cache.setdefault(grid_key, {})
            return kdtree, areas_cache

    def _interpolate(self, type, mid, grid, impulse_responses):
        if self.interp_order is None:
            return grid, impulse_responses

        label = f"{type}_{mid}"

        if label not in self._ir_interp_cache:
            self._ir_interp_cache[label], _ = spherical_interpolation(
                grid,
                impulse_responses,
                self.interp_grid,
                spherical_harmonics_order=self.interp_order,
                axis=-2,
            )

        return self.interp_grid, self._ir_interp_cache[label]

    def _get_measurement_index(self, meas_id, labels):
        if isinstance(meas_id, int):
            return meas_id
        elif labels is not None:
            idx = labels.index(meas_id)
            if idx >= 0:
                return idx
            else:
                raise KeyError(f"Measurement id {meas_id} not found")

        raise ValueError(f"Measurement id {meas_id} not found")

    def get_mic_position(self, measurement_id):
        """
        Get the position of source with id `measurement_id`

        Parameters
        ----------
        measurement_id: int or str
            The id of the source
        """
        mid = self._get_measurement_index(measurement_id, self.mic_labels)

        if not (0 <= mid < self.mic_locs.shape[1]):
            raise ValueError(f"Microphone id {mid} not found")

        return self.mic_locs[:, mid]

    def get_source_position(self, measurement_id):
        """
        Get the position of source with id `measurement_id`

        Parameters
        ----------
        measurement_id: int or str
            The id of the source
        """
        mid = self._get_measurement_index(measurement_id, self.source_labels)

        if not (0 <= mid < self.source_locs.shape[1]):
            raise ValueError(f"Source id {mid} not found")

        # convert to cartesian since the sources are stored by
        # default in spherical coordinates
        pos = spher2cart(*self.source_locs[:, mid])

        return pos

    def get_mic_directivity(self, measurement_id, orientation):
        """
        Get a directivity for a microphone

        Parameters
        ----------
        measurement_id: int or str
            The id of the microphone
        orientation: Rotation3D
            The orientation of the directivity pattern
        """
        mid = self._get_measurement_index(measurement_id, self.mic_labels)

        if not (0 <= mid < self.mic_locs.shape[1]):
            raise ValueError(f"Microphone id {mid} not found")

        # select the measurements corresponding to the mic id
        ir = self.impulse_responses[:, mid, :]
        with self._cache_lock:
            if self._src_grid_cache is None:
                self._src_grid_cache = GridSphere(spherical_points=self.source_locs[:2])
            src_grid = self._src_grid_cache

        # interpolate the IR
        grid, ir = self._interpolate("mic", mid, src_grid, ir)

        grid_key = "interp" if self.interp_order is not None else "src"
        local_kdtree, areas_cache = self._get_shared_grid_caches(grid_key, grid)
        with self._cache_lock:
            band_cache = self._band_energy_cache.setdefault(("mic", mid), {})
        dir_obj = MeasuredDirectivity(
            orientation,
            grid,
            ir,
            self.fs,
            _local_kdtree=local_kdtree,
            _areas_cache=areas_cache,
            _band_energy_cache=band_cache,
            _cache_lock=self._cache_lock,
        )
        return dir_obj

    def get_source_directivity(self, measurement_id, orientation):
        """
        Get a directivity for a source

        Parameters
        ----------
        measurement_id: int or str
            The id of the source
        orientation: Rotation3D
            The orientation of the directivity pattern
        """
        mid = self._get_measurement_index(measurement_id, self.source_labels)

        if not (0 <= mid < self.source_locs.shape[1]):
            raise ValueError(f"Source id {mid} not found")

        # select the measurements corresponding to the mic id
        ir = self.impulse_responses[mid, :, :]

        # here we need to swap the coordinate types
        with self._cache_lock:
            if self._mic_grid_cache is None:
                mic_pos = np.array(cart2spher(self.mic_locs))
                self._mic_grid_cache = GridSphere(spherical_points=mic_pos[:2])
            mic_grid = self._mic_grid_cache

        # interpolate the IR
        grid, ir = self._interpolate("source", mid, mic_grid, ir)

        grid_key = "interp" if self.interp_order is not None else "mic"
        local_kdtree, areas_cache = self._get_shared_grid_caches(grid_key, grid)
        with self._cache_lock:
            band_cache = self._band_energy_cache.setdefault(("source", mid), {})
        dir_obj = MeasuredDirectivity(
            orientation,
            grid,
            ir,
            self.fs,
            _local_kdtree=local_kdtree,
            _areas_cache=areas_cache,
            _band_energy_cache=band_cache,
            _cache_lock=self._cache_lock,
        )
        return dir_obj
