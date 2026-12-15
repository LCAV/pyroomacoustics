# Compiled, stateless, thread-safe 3D acoustic room simulator
# Copyright (C) 2026  Robin Scheibler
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
"""Stateless, thread-safe ``Simulator`` and functional ``compute_rir`` shortcut."""

import math
import warnings
from types import SimpleNamespace
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.signal import sosfiltfilt

from .. import libroom
from ..acoustics import AntoniOctaveFilterBank
from ..directivities import MeasuredDirectivity
from ..doa import fibonacci_spherical_sampling
from ..parameters import get_num_threads
from ..utilities import design_highpass_filter_sos
from .config import ISMConfig, RayTracingConfig, RIRConfig, SeedLike
from .geometry import AnechoicGeometry, RoomGeometry
from .ism import compute_ism_rir
from .medium import Medium
from .noise import _is_directional_directivity
from .result import ISMPaths, RIRResult
from .rt import compute_rt_rir
from .transducers import (
    MicrophonesInput,
    SourcesInput,
    normalize_microphones,
    normalize_sources,
)


def _pack_rirs(
    grid: List[List[np.ndarray]],
    min_len: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack a jagged ``[mic][src]`` list of 1D arrays into ``(M, S, L)`` + ``lengths``."""
    M = len(grid)
    S = len(grid[0]) if M > 0 else 0
    lengths = np.empty((M, S), dtype=np.int64)
    max_len = int(min_len)
    dtypes = []
    for m in range(M):
        for s in range(S):
            arr = grid[m][s]
            n = int(arr.shape[0])
            lengths[m, s] = n
            if n > max_len:
                max_len = n
            dtypes.append(arr.dtype)

    out_dtype = np.result_type(*dtypes) if dtypes else np.float64
    out = np.zeros((M, S, max_len), dtype=out_dtype)
    for m in range(M):
        for s in range(S):
            n = int(lengths[m, s])
            if n > 0:
                out[m, s, :n] = grid[m][s]
    return out, lengths


class Simulator:
    """
    Compiled, stateless, thread-safe 3D room acoustics simulator.

    Constructing ``Simulator`` builds and caches the immutable C++
    ``libroom.Geometry`` (with its BVH for general meshes), the octave-band
    filterbank, air absorption coefficients, and high-pass filter coefficients.
    Every call to :py:meth:`compute_rir` is completely stateless and safe to
    invoke concurrently from multiple threads on the same ``Simulator`` instance.

    This class never reads global ``pyroomacoustics.constants`` or
    ``pyroomacoustics.random``.

    Parameters
    ----------
    geometry : RoomGeometry
        Immutable 3D room geometry (``RoomGeometry``, ``ShoeBoxGeometry``, or
        ``AnechoicGeometry``).
    fs : int or float, optional
        Sampling frequency in Hz (default: ``16000``).
    medium : Medium, optional
        Acoustic medium properties (default: ``Medium()``).
    ism : ISMConfig or None, optional
        Image Source Model configuration. Set to ``None`` to disable ISM
        (requires ``rt`` to be enabled). Default: ``ISMConfig()``.
    rt : RayTracingConfig or None, optional
        Ray Tracing configuration. Set to ``None`` to disable RT (default).
    rir : RIRConfig, optional
        RIR synthesis & filtering configuration (default: ``RIRConfig()``).
    num_threads : int, optional
        Number of C++ worker threads. Defaults to OS/env thread count from
        :py:func:`~pyroomacoustics.parameters.get_num_threads`.
    """

    def __init__(
        self,
        geometry: RoomGeometry,
        fs: Union[int, float] = 16000,
        *,
        medium: Optional[Medium] = None,
        ism: Optional[ISMConfig] = ISMConfig(),
        rt: Optional[RayTracingConfig] = None,
        rir: Optional[RIRConfig] = None,
        num_threads: Optional[int] = None,
    ):
        if not isinstance(geometry, RoomGeometry):
            raise TypeError(
                f"`geometry` must be a RoomGeometry instance (got {type(geometry).__name__})."
            )
        if isinstance(fs, (bool, np.bool_)):
            raise TypeError(f"`fs` must be an int or float (got {type(fs).__name__}).")
        fs_float = float(fs)
        if not math.isfinite(fs_float) or fs_float <= 0.0:
            raise ValueError(f"`fs` must be finite and positive (got {fs}).")
        fs_val: Union[int, float] = (
            int(fs) if isinstance(fs, (int, np.integer)) else fs_float
        )

        if isinstance(geometry, AnechoicGeometry):
            if rt is not None:
                raise ValueError("Ray tracing is not supported on an AnechoicGeometry.")
            if ism is None:
                ism = ISMConfig(max_order=0)
            else:
                ism = ISMConfig(
                    max_order=0,
                    use_rand_ism=ism.use_rand_ism,
                    max_rand_disp=ism.max_rand_disp,
                )
        elif ism is None and rt is None:
            raise ValueError(
                "At least one of `ism` or `rt` must be enabled (not None)."
            )
        elif not np.isfinite(geometry.volume) or geometry.volume <= 0.0:
            raise ValueError(
                "Simulation requires a room geometry with finite positive "
                f"volume (got volume={geometry.volume}; check outward "
                "wall/face winding or call geometry.oriented())."
            )

        self._geometry: RoomGeometry = geometry
        self._fs: Union[int, float] = fs_val
        self._medium: Medium = Medium() if medium is None else medium
        self._ism: Optional[ISMConfig] = ism
        self._rt: Optional[RayTracingConfig] = rt
        self._rir: RIRConfig = RIRConfig() if rir is None else rir

        if num_threads is None:
            self._num_threads: int = max(1, int(get_num_threads() or 1))
        else:
            nt = int(num_threads)
            if nt < 1:
                raise ValueError(f"`num_threads` must be >= 1 (got {num_threads}).")
            self._num_threads = nt

        # Compile octave filterbank, air absorption, and HPF once.
        self._octave_bands = AntoniOctaveFilterBank(
            fs=self._fs,
            n_fft=self._rir.octave_bands_n_fft,
            base_frequency=self._rir.octave_bands_base_freq,
            slope=0,
        )
        self._air_abs_coeffs: Optional[np.ndarray] = (
            self._medium.get_air_absorption_coeffs(self._octave_bands)
        )
        if self._rir.hpf_enable:
            self._hpf_sos: Optional[np.ndarray] = design_highpass_filter_sos(
                self._fs, self._rir.hpf_fc, **dict(self._rir.hpf_kwargs)
            )
        else:
            self._hpf_sos = None

        # Compile immutable C++ Geometry (with BVH for non-shoebox rooms).
        self._cpp_geometry: Optional[libroom.Geometry] = geometry.compile(
            self._octave_bands
        )
        self._n_bands: int = (
            int(self._cpp_geometry.n_bands) if self._cpp_geometry is not None else 1
        )

        # Precompute RT parameters if RT is enabled.
        self._rt_params: Optional[libroom.RTParams] = None
        self._rt_n_rays: int = 0
        self._rt_hist_bin_size: float = 0.0
        self._rt_hist_bin_size_samples: int = 0
        self._rt_default_mic_dirs: Optional[np.ndarray] = None

        if self._rt is not None:
            # Small epsilon guards exact integer sample counts (e.g. k/fs * fs).
            hbss = max(1, math.floor(self._fs * self._rt.hist_bin_size + 1e-12))
            hbs = hbss / self._fs
            self._rt_hist_bin_size_samples = hbss
            self._rt_hist_bin_size = hbs

            c = self._medium.speed_of_sound
            if self._rt.n_rays is None:
                target_mean_hit_count = 20
                k1 = self._geometry.volume / (
                    math.pi * (self._rt.receiver_radius**2) * c * hbs
                )
                n_rays = max(1, int(target_mean_hit_count * k1))
                if n_rays > 100000:
                    warnings.warn(
                        "The number of rays automatically chosen for ray tracing "
                        f"({n_rays}) is larger than 100000, which may result in "
                        "slow simulation. Consider specifying `n_rays` or increasing "
                        "`receiver_radius` in RayTracingConfig."
                    )
            else:
                n_rays = self._rt.n_rays
            self._rt_n_rays = n_rays

            is_hybrid = self._ism is not None
            ism_order = self._ism.max_order if is_hybrid else 0
            self._rt_params = libroom.RTParams(
                sound_speed=float(c),
                energy_thres=float(self._rt.energy_thres),
                time_thres=float(self._rt.time_thres),
                receiver_radius=float(self._rt.receiver_radius),
                hist_bin_size=float(hbs),
                is_hybrid_sim=bool(is_hybrid),
                ism_order=int(ism_order),
            )
            self._rt_default_mic_dirs = np.ascontiguousarray(
                fibonacci_spherical_sampling(self._rt.receiver_n_directions).T,
                dtype=np.float32,
            )

    @property
    def geometry(self) -> RoomGeometry:
        return self._geometry

    @property
    def fs(self) -> Union[int, float]:
        return self._fs

    @property
    def medium(self) -> Medium:
        return self._medium

    @property
    def ism(self) -> Optional[ISMConfig]:
        return self._ism

    @property
    def rt(self) -> Optional[RayTracingConfig]:
        return self._rt

    @property
    def rir(self) -> RIRConfig:
        return self._rir

    @property
    def num_threads(self) -> int:
        return self._num_threads

    @property
    def octave_bands(self) -> AntoniOctaveFilterBank:
        return self._octave_bands

    @property
    def air_absorption(self) -> Optional[np.ndarray]:
        return self._air_abs_coeffs

    @property
    def cpp_geometry(self) -> Optional[libroom.Geometry]:
        """Compiled immutable C++ ``libroom.Geometry`` (``None`` for anechoic)."""
        return self._cpp_geometry

    def _run_ism_for_source(
        self,
        src,
        mic_locs_f64: np.ndarray,
        mic_locs_f32: np.ndarray,
        mics_inside: np.ndarray,
        rng: np.random.Generator,
        *,
        return_paths: bool = False,
    ):
        """Run ISM for one source, returning (images_3xN, damping_BxN, vis_MxN, dirs_Mx3xN, paths)."""
        n_mics = mic_locs_f32.shape[0]
        src_pos_f32 = src.position.astype(np.float32)
        wall_seq_data: Optional[np.ndarray] = None
        wall_seq_offsets: Optional[np.ndarray] = None

        if self._geometry.is_anechoic:
            images = src_pos_f32[:, None].copy()  # (3, 1)
            damping = np.ones((1, 1), dtype=np.float32)
            orders = np.zeros(1, dtype=np.int32)
            orders_xyz = np.zeros((3, 1), dtype=np.int32)
            gen_walls = np.array([-1], dtype=np.int32)
            visible_mics = np.ones((n_mics, 1), dtype=bool)

            delta = mic_locs_f32 - src_pos_f32[None, :]  # (M, 3)
            norms = np.linalg.norm(delta, axis=1, keepdims=True)
            unit_dirs = np.divide(
                delta,
                norms,
                out=np.zeros_like(delta),
                where=norms > 0.0,
            )
            src_dirs_m3n = unit_dirs[:, :, None]  # (M, 3, 1)
            n_images = 1
        else:
            is_hybrid = self._rt is not None
            ism_res = self._cpp_geometry.image_source_model(
                src_pos_f32,
                mic_locs_f32,
                self._ism.max_order,
                is_hybrid,
            )
            n_images = int(ism_res.n_images)
            if n_images > 0:
                images = np.array(ism_res.images, dtype=np.float32, copy=True)
                damping = np.array(ism_res.attenuations, dtype=np.float32, copy=True)
                orders = (
                    np.array(ism_res.orders, dtype=np.int32, copy=True)
                    if return_paths
                    else None
                )
                orders_xyz = (
                    np.array(ism_res.orders_xyz, dtype=np.int32, copy=True)
                    if return_paths
                    else None
                )
                gen_walls = (
                    np.array(ism_res.gen_walls, dtype=np.int32, copy=True)
                    if return_paths
                    else None
                )
                visible_mics = np.array(ism_res.visible_mics, dtype=bool, copy=True)
                if return_paths and len(ism_res.wall_seq_offsets) > 0:
                    wall_seq_data = np.array(
                        ism_res.wall_seq_data, dtype=np.int32, copy=True
                    )
                    wall_seq_offsets = np.array(
                        ism_res.wall_seq_offsets, dtype=np.int32, copy=True
                    )
                src_dirs_m3n = (
                    np.asarray(ism_res.source_directions, dtype=np.float32)
                    .reshape((3, n_images, n_mics))
                    .transpose(2, 0, 1)
                    .copy()
                )
                if self._ism.use_rand_ism:
                    max_disp = self._ism.max_rand_disp
                    disp = rng.uniform(-max_disp, max_disp, size=(3, n_images))
                    images = images + disp.astype(np.float32)

                # Mask microphones located outside the room.
                if not np.all(mics_inside):
                    visible_mics[~mics_inside, :] = False
            else:
                images = np.zeros((3, 0), dtype=np.float32)
                damping = np.zeros((self._n_bands, 0), dtype=np.float32)
                orders = np.zeros(0, dtype=np.int32)
                orders_xyz = np.zeros((3, 0), dtype=np.int32)
                gen_walls = np.zeros(0, dtype=np.int32)
                visible_mics = np.zeros((n_mics, 1), dtype=bool)
                src_dirs_m3n = np.zeros((n_mics, 3, 1), dtype=np.float32)

        paths: Optional[ISMPaths] = None
        if return_paths:
            paths = ISMPaths(
                images=images.T.copy(),  # (N, 3)
                orders=orders,
                orders_xyz=orders_xyz.T.copy(),  # (N, 3)
                gen_walls=gen_walls,
                attenuations=damping,
                visible_mics=(
                    visible_mics if n_images > 0 else np.zeros((n_mics, 0), dtype=bool)
                ),
                source_directions=(
                    src_dirs_m3n.transpose(0, 2, 1).copy()
                    if n_images > 0
                    else np.zeros((n_mics, 0, 3), dtype=np.float32)
                ),
                source_position=src.position.copy(),
                mic_positions=mic_locs_f64.copy(),
                _geometry=self._geometry,
                _wall_seq_data=wall_seq_data,
                _wall_seq_offsets=wall_seq_offsets,
            )
        return images, damping, visible_mics, src_dirs_m3n, paths

    def compute_rir(
        self,
        sources: SourcesInput,
        mics: MicrophonesInput,
        *,
        seed: SeedLike = None,
        return_components: bool = False,
        return_paths: bool = False,
    ) -> RIRResult:
        """
        Compute Room Impulse Responses between every microphone and source.

        Stateless, repeatable for a fixed ``seed``, and safe to call
        concurrently across threads on the same ``Simulator``.

        Parameters
        ----------
        sources : Source, sequence of Source, or array_like of shape (3,) or (S, 3)
            Source specifications or 3D positions (omnidirectional).
        mics : Microphone, sequence of Microphone, or array_like of shape (3,) or (M, 3)
            Microphone specifications or 3D positions (omnidirectional).
        seed : int, SeedSequence, Generator, or None, optional
            Explicit seed or ``np.random.Generator`` controlling all stochastic
            steps (randomized ISM, C++ ray tracing scattering, and RT tail
            synthesis).
        return_components : bool, optional
            If ``True``, populate ``result.ism_rirs`` and ``result.rt_rirs``.
        return_paths : bool, optional
            If ``True``, populate ``result.ism_paths`` with image source geometry.

        Returns
        -------
        RIRResult
        """
        src_tuple = normalize_sources(sources)
        mic_tuple = normalize_microphones(mics)
        n_sources = len(src_tuple)
        n_mics = len(mic_tuple)

        # Validate that all sources lie inside the room (reusing compiled C++ Geometry).
        if not self._geometry.is_anechoic:
            for s_idx, src in enumerate(src_tuple):
                if not self._cpp_geometry.contains(
                    src.position.astype(np.float32), True
                ):
                    raise ValueError(
                        f"Source {s_idx} at {src.position.tolist()} is outside the room."
                    )

        rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )

        mic_locs_f64 = np.vstack([m.position for m in mic_tuple])  # (M, 3)
        mic_locs_f32 = np.ascontiguousarray(mic_locs_f64, dtype=np.float32)

        if self._geometry.is_anechoic:
            mics_inside = np.ones(n_mics, dtype=bool)
        else:
            mics_inside = np.array(
                [
                    self._cpp_geometry.contains(mic_locs_f32[m], True)
                    for m in range(n_mics)
                ],
                dtype=bool,
            )

        # --- Stage 1: ISM geometry ---
        ism_data = None
        ism_paths_list: Optional[List[ISMPaths]] = [] if return_paths else None
        if self._ism is not None:
            ism_data = []
            for src in src_tuple:
                images, damping, vis_mics, src_dirs_m3n, paths = (
                    self._run_ism_for_source(
                        src,
                        mic_locs_f64,
                        mic_locs_f32,
                        mics_inside,
                        rng,
                        return_paths=return_paths,
                    )
                )
                ism_data.append((images, damping, vis_mics, src_dirs_m3n))
                if return_paths:
                    ism_paths_list.append(paths)

        # --- Stage 2: Ray tracing histograms ---
        rt_histograms = None
        rt_dir_responses = None
        if self._rt is not None:
            mic_specs = []
            rt_dir_responses = []
            for mic in mic_tuple:
                d = mic.directivity
                if d is None:
                    mic_specs.append(libroom.MicSpec3D(mic.position.astype(np.float32)))
                    rt_dir_responses.append(
                        {
                            "response": np.ones(1, dtype=np.float64),
                            "is_impulse_response": False,
                        }
                    )
                else:
                    if isinstance(d, MeasuredDirectivity):
                        dir_vectors = np.ascontiguousarray(
                            d.get_direction_vectors(), dtype=np.float32
                        )
                    else:
                        dir_vectors = self._rt_default_mic_dirs
                    mic_specs.append(
                        libroom.MicSpec3D(mic.position.astype(np.float32), dir_vectors)
                    )
                    rt_dir_responses.append(
                        {
                            "response": d.get_response_cartesian(dir_vectors),
                            "is_impulse_response": d.is_impulse_response,
                        }
                    )

            rt_histograms = [[None] * n_sources for _ in range(n_mics)]
            for s, src in enumerate(src_tuple):
                cpp_seed = int(
                    rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64)
                )
                src_pos_f32 = src.position.astype(np.float32)
                if src.directivity is None:
                    rt_res = self._cpp_geometry.ray_tracing(
                        src_pos_f32,
                        mic_specs,
                        self._rt_n_rays,
                        self._rt_params,
                        self._num_threads,
                        cpp_seed,
                    )
                else:
                    src_dirs, src_energies = src.directivity.sample_rays(
                        self._rt_n_rays
                    )
                    src_dirs_f32 = np.ascontiguousarray(src_dirs, dtype=np.float32)
                    src_energies_arr = np.asarray(src_energies, dtype=np.float32)
                    if src_energies_arr.ndim == 1:
                        src_energies_arr = src_energies_arr[:, None]
                    if src_energies_arr.shape[1] not in (1, self._n_bands):
                        raise ValueError(
                            f"Source {s} directivity returned {src_energies_arr.shape[1]} "
                            f"frequency bands, which is incompatible with the room's "
                            f"{self._n_bands} band(s). Use multi-band wall materials "
                            "or matching octave-band settings."
                        )
                    src_energies_f32 = np.ascontiguousarray(
                        np.broadcast_to(
                            src_energies_arr, (self._rt_n_rays, self._n_bands)
                        ),
                        dtype=np.float32,
                    )
                    rt_res = self._cpp_geometry.ray_tracing(
                        src_pos_f32,
                        mic_specs,
                        src_dirs_f32,
                        src_energies_f32,
                        self._rt_params,
                        self._num_threads,
                        cpp_seed,
                    )

                for m in range(n_mics):
                    if mics_inside[m]:
                        rt_histograms[m][s] = rt_res.histograms[m]
                    else:
                        rt_histograms[m][s] = [
                            np.zeros((self._n_bands, 1), dtype=np.float32)
                            for _ in range(mic_specs[m].n_dirs)
                        ]

        # --- Stage 3: RIR synthesis ---
        c = self._medium.speed_of_sound
        fdl = self._rir.frac_delay_length
        lut_gran = self._rir.sinc_lut_granularity
        vol = self._geometry.volume

        rir_grid: List[List[np.ndarray]] = [[] for _ in range(n_mics)]
        ism_grid: Optional[List[List[np.ndarray]]] = (
            [[] for _ in range(n_mics)]
            if (return_components and self._ism is not None)
            else None
        )
        rt_grid: Optional[List[List[np.ndarray]]] = (
            [[] for _ in range(n_mics)]
            if (return_components and self._rt is not None)
            else None
        )

        for m, mic in enumerate(mic_tuple):
            for s, src in enumerate(src_tuple):
                parts = []

                if self._ism is not None:
                    images, damping, vis_mics, src_dirs_m3n = ism_data[s]
                    src_view = SimpleNamespace(
                        images=images,
                        damping=damping,
                        directivity=src.directivity,
                    )
                    ir_ism = compute_ism_rir(
                        src_view,
                        mic.position,
                        mic.directivity,
                        src_dirs_m3n[m, :, :],
                        vis_mics[m, :],
                        fdl,
                        c,
                        self._fs,
                        self._octave_bands,
                        min_phase=self._rir.min_phase,
                        air_abs_coeffs=self._air_abs_coeffs,
                        sinc_lut_granularity=lut_gran,
                        num_threads=self._num_threads,
                    )
                    parts.append(ir_ism)
                    if ism_grid is not None:
                        ism_grid[m].append(ir_ism)

                if self._rt is not None:
                    t0 = float(np.linalg.norm(src.position - mic.position) / c)
                    ir_rt = compute_rt_rir(
                        t0,
                        rt_histograms[m][s],
                        rt_dir_responses[m],
                        self._rt_hist_bin_size,
                        self._rt_hist_bin_size_samples,
                        vol,
                        fdl,
                        c,
                        self._fs,
                        self._octave_bands,
                        air_abs_coeffs=self._air_abs_coeffs,
                        rng=rng,
                        num_threads=self._num_threads,
                    )
                    parts.append(ir_rt)
                    if rt_grid is not None:
                        rt_grid[m].append(ir_rt)

                if len(parts) == 1:
                    rir = parts[0]
                else:
                    max_len = max(r.shape[0] for r in parts)
                    rir = np.zeros(max_len, dtype=np.float64)
                    for r in parts:
                        rir[: r.shape[0]] += r

                if self._hpf_sos is not None and rir.size > 0 and np.any(rir != 0):
                    default_padlen = 3 * (2 * self._hpf_sos.shape[0] + 1)
                    if rir.size > default_padlen:
                        rir = np.ascontiguousarray(sosfiltfilt(self._hpf_sos, rir))
                    elif rir.size > 1:
                        rir = np.ascontiguousarray(
                            sosfiltfilt(self._hpf_sos, rir, padlen=rir.size - 1)
                        )

                rir_grid[m].append(rir)

        rirs, lengths = _pack_rirs(rir_grid)

        ism_rirs = None
        if ism_grid is not None:
            ism_rirs, _ = _pack_rirs(ism_grid, min_len=rirs.shape[2])

        rt_rirs = None
        if rt_grid is not None:
            rt_rirs, _ = _pack_rirs(rt_grid, min_len=rirs.shape[2])

        has_dir_mics = any(
            _is_directional_directivity(m.directivity) for m in mic_tuple
        )

        return RIRResult(
            rirs=rirs,
            lengths=lengths,
            fs=self._fs,
            ism_rirs=ism_rirs,
            rt_rirs=rt_rirs,
            ism_paths=ism_paths_list,
            mic_positions=mic_locs_f64.copy(),
            speed_of_sound=self._medium.speed_of_sound,
            has_directional_mics=has_dir_mics,
        )


def compute_rir(
    geometry: RoomGeometry,
    sources: SourcesInput,
    mics: MicrophonesInput,
    *,
    fs: Union[int, float] = 16000,
    medium: Optional[Medium] = None,
    ism: Optional[ISMConfig] = ISMConfig(),
    rt: Optional[RayTracingConfig] = None,
    rir: Optional[RIRConfig] = None,
    num_threads: Optional[int] = None,
    seed: SeedLike = None,
    return_components: bool = False,
    return_paths: bool = False,
) -> RIRResult:
    """
    One-line functional shortcut for stateless RIR simulation.

    Constructs a :py:class:`Simulator` and immediately evaluates
    :py:meth:`Simulator.compute_rir`. For repeated simulations in the same room
    (e.g., moving sources/receivers or dataset generation), create a
    :py:class:`Simulator` once and reuse it to amortize BVH and filterbank
    setup.
    """
    sim = Simulator(
        geometry,
        fs=fs,
        medium=medium,
        ism=ism,
        rt=rt,
        rir=rir,
        num_threads=num_threads,
    )
    return sim.compute_rir(
        sources,
        mics,
        seed=seed,
        return_components=return_components,
        return_paths=return_paths,
    )
