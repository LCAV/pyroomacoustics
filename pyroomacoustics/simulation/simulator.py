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

import concurrent.futures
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
from .config import DynamicConfig, ISMConfig, RayTracingConfig, RIRConfig, SeedLike
from .dynamic import (
    DynamicResult,
    _eval_pos_clamped,
    _eval_rot_clamped,
    build_dynamic_ism_scene,
    rotate_directivity_for_anchor,
)
from .geometry import AnechoicGeometry, RoomGeometry
from .ism import compute_ism_rir
from .medium import Medium
from .noise import _is_directional_directivity, _resolve_rng
from .result import ISMPaths, RIRResult
from .rt import MarginalRTHistogram, compute_rt_rirs_group
from .transducers import (
    Microphone,
    MicrophonesInput,
    Source,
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
    dynamic : DynamicConfig, optional
        Dynamic (moving source / receiver) simulation configuration (default:
        ``DynamicConfig()``).
    num_threads : int, optional
        Number of worker threads for C++ simulation kernels and Stage 3
        RIR synthesis. Defaults to OS/env thread count from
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
        dynamic: Optional[DynamicConfig] = None,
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
        if dynamic is not None and not isinstance(dynamic, DynamicConfig):
            raise TypeError(
                f"`dynamic` must be a DynamicConfig instance or None (got {type(dynamic).__name__})."
            )
        self._dynamic: DynamicConfig = DynamicConfig() if dynamic is None else dynamic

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
        self._rt_default_dir_grid: Optional[libroom.DirectionGrid] = None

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
            self._rt_default_dir_grid = libroom.DirectionGrid(self._rt_default_mic_dirs)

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
    def dynamic(self) -> DynamicConfig:
        return self._dynamic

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
        src_pos: np.ndarray,
        mic_locs_f64: np.ndarray,
        mic_locs_f32: np.ndarray,
        mics_inside: np.ndarray,
        rng: np.random.Generator,
        *,
        return_paths: bool = False,
        rx_to_umic: Optional[np.ndarray] = None,
        all_rx_locs_f64: Optional[np.ndarray] = None,
    ):
        """Run ISM for one unique source position, returning (images_3xN, damping_BxN, vis_UxN, dirs_Ux3xN, paths)."""
        n_mics = mic_locs_f32.shape[0]
        src_pos_f32 = src_pos.astype(np.float32)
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
                self._num_threads,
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
            vis_out = (
                visible_mics if n_images > 0 else np.zeros((n_mics, 0), dtype=bool)
            )
            dirs_out = (
                src_dirs_m3n.transpose(0, 2, 1).copy()
                if n_images > 0
                else np.zeros((n_mics, 0, 3), dtype=np.float32)
            )
            if rx_to_umic is not None:
                vis_out = vis_out[rx_to_umic]
                dirs_out = dirs_out[rx_to_umic]
            mic_pos_out = (
                all_rx_locs_f64.copy()
                if all_rx_locs_f64 is not None
                else mic_locs_f64.copy()
            )
            paths = ISMPaths(
                images=images.T.copy(),  # (N, 3)
                orders=orders,
                orders_xyz=orders_xyz.T.copy(),  # (N, 3)
                gen_walls=gen_walls,
                attenuations=damping,
                visible_mics=vis_out,
                source_directions=dirs_out,
                source_position=src_pos.copy(),
                mic_positions=mic_pos_out,
                _geometry=self._geometry,
                _wall_seq_data=wall_seq_data,
                _wall_seq_offsets=wall_seq_offsets,
            )
        return images, damping, visible_mics, src_dirs_m3n, paths

    def _run_rt_stage(
        self,
        *,
        tx_positions: List[np.ndarray],
        tx_dirs: List[Optional[object]],
        tx_to_usrc: List[int],
        unique_mic_positions: List[np.ndarray],
        umic_locs_f32: np.ndarray,
        umics_inside: np.ndarray,
        rx_dirs: List[Optional[object]],
        rx_to_umic: List[int],
        rng: np.random.Generator,
        fdl: int,
        stage3_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    ) -> Tuple[List[List[np.ndarray]], Optional[concurrent.futures.ThreadPoolExecutor]]:
        """
        Execute Stage 2 RT ray tracing and Stage 3 RT RIR synthesis for static
        channel positions/directivities, returning ``rt_by_rx_tx[rx][tx]``.
        """
        n_rx = len(rx_dirs)
        n_tx = len(tx_dirs)
        n_umics = len(unique_mic_positions)

        # Build co-located receiver groups sharing one C++ MicSpec3D and
        # one directional histogram (preserving binaural IACC / Ambisonics
        # coherence across co-located channels).
        umic_rx_indices: List[List[int]] = [[] for _ in range(n_umics)]
        for rx_idx, u_m in enumerate(rx_to_umic):
            umic_rx_indices[u_m].append(rx_idx)

        mic_specs = []
        rt_groups = []  # list of dicts: {u_m, rx_indices, dir_responses}
        # Share one C++ DirectionGrid across rotated orientations of the same
        # measured grid (rotating incoming ray directions into local frame).
        local_dir_grids = {}
        max_rt_dirs = self._rt.receiver_n_directions

        for u_m in range(n_umics):
            pos_f32 = umic_locs_f32[u_m]
            rx_list = umic_rx_indices[u_m]

            # Group channels at u_m by their directional grid & orientation.
            # Each entry: (dv_world, c_grid, inv_rot_or_None, [rx_idx, ...])
            dir_grid_groups = []
            grid_key_to_idx = {}
            omni_rxs = []

            for rx_idx in rx_list:
                d = rx_dirs[rx_idx]
                if not _is_directional_directivity(d):
                    omni_rxs.append(rx_idx)
                else:
                    if (
                        isinstance(d, MeasuredDirectivity)
                        and d.n_directions <= max_rt_dirs
                    ):
                        local_f32 = np.ascontiguousarray(
                            d._local_dirs, dtype=np.float32
                        )
                        local_key_arr = local_f32 + np.float32(0.0)
                        l_key = (local_f32.shape, local_key_arr.tobytes())
                        c_grid = local_dir_grids.get(l_key)
                        if c_grid is None:
                            c_grid = libroom.DirectionGrid(local_f32)
                            local_dir_grids[l_key] = c_grid
                        inv_rot = np.ascontiguousarray(
                            d._orientation._rot_matrix.T, dtype=np.float32
                        )
                        inv_rot_key = (inv_rot + np.float32(0.0)).tobytes()
                        g_key = ("measured", l_key, inv_rot_key)
                        dv = None  # native measured group uses d._irs directly
                    else:
                        dv = self._rt_default_mic_dirs
                        c_grid = self._rt_default_dir_grid
                        inv_rot = None
                        g_key = ("default",)
                    g_idx = grid_key_to_idx.get(g_key)
                    if g_idx is None:
                        g_idx = len(dir_grid_groups)
                        grid_key_to_idx[g_key] = g_idx
                        dir_grid_groups.append((dv, c_grid, inv_rot, [rx_idx]))
                    else:
                        dir_grid_groups[g_idx][3].append(rx_idx)

            if not dir_grid_groups:
                # Pure omnidirectional group at u_m
                mic_specs.append(libroom.MicSpec3D(pos_f32))
                dir_resps = [
                    {
                        "response": np.full(
                            1,
                            (
                                1.0
                                if rx_dirs[rx_idx] is None
                                else float(rx_dirs[rx_idx]._gain)
                            ),
                            dtype=np.float64,
                        ),
                        "is_impulse_response": False,
                    }
                    for rx_idx in omni_rxs
                ]
                rt_groups.append(
                    {
                        "u_m": u_m,
                        "rx_indices": omni_rxs,
                        "dir_responses": dir_resps,
                    }
                )
            else:
                # Any co-located omni channels (e.g. FOA W channel alongside
                # X/Y/Z) share the first directional grid at u_m so all
                # co-located channels trace once and share stochastic draws.
                if omni_rxs:
                    first_dv, first_grid, first_rot, first_rxs = dir_grid_groups[0]
                    merged_rxs = sorted(first_rxs + omni_rxs)
                    dir_grid_groups[0] = (
                        first_dv,
                        first_grid,
                        first_rot,
                        merged_rxs,
                    )

                for dv, c_grid, inv_rot, grp_rxs in dir_grid_groups:
                    if inv_rot is None:
                        mic_specs.append(libroom.MicSpec3D(pos_f32, c_grid))
                    else:
                        mic_specs.append(libroom.MicSpec3D(pos_f32, c_grid, inv_rot))
                    n_grp_dirs = c_grid.n_dirs
                    dir_resps = []
                    for rx_idx in grp_rxs:
                        d = rx_dirs[rx_idx]
                        if not _is_directional_directivity(d):
                            gain = 1.0 if d is None else float(d._gain)
                            dir_resps.append(
                                {
                                    "response": np.full(
                                        n_grp_dirs, gain, dtype=np.float64
                                    ),
                                    "is_impulse_response": False,
                                }
                            )
                        elif dv is None:
                            # Native measured group: bin i in c_grid maps 1:1 to d._irs[i]
                            dir_resps.append(
                                {
                                    "response": d._irs,
                                    "is_impulse_response": True,
                                }
                            )
                        else:
                            dir_resps.append(
                                {
                                    "response": d.get_response_cartesian(dv),
                                    "is_impulse_response": d.is_impulse_response,
                                }
                            )
                    rt_groups.append(
                        {
                            "u_m": u_m,
                            "rx_indices": grp_rxs,
                            "dir_responses": dir_resps,
                        }
                    )

        # Order groups by their earliest receiver channel index for
        # deterministic RNG ordering matching single-channel inputs.
        order = sorted(
            range(len(rt_groups)), key=lambda i: rt_groups[i]["rx_indices"][0]
        )
        rt_groups = [rt_groups[i] for i in order]
        mic_specs = [mic_specs[i] for i in order]

        # Deduplicate identical co-located (source_pos, source_directivity) RT passes
        # and track `tx_to_rt_src` so Stage 3 RT synthesis also shares draws across
        # identical co-located source channels.
        rt_group_histograms = []
        cached_src_rt: List[Tuple[int, object]] = []
        tx_to_rt_src: List[int] = []
        rt_src_positions: List[np.ndarray] = []
        for tx in range(n_tx):
            u_s = tx_to_usrc[tx]
            s_dir = tx_dirs[tx]
            rt_src_idx = None
            for idx_prev, (prev_u_s, prev_dir) in enumerate(cached_src_rt):
                if prev_u_s != u_s:
                    continue
                same_dir = False
                if prev_dir is s_dir:
                    same_dir = True
                elif prev_dir is not None and s_dir is not None:
                    try:
                        same_dir = bool(prev_dir == s_dir)
                    except Exception:
                        same_dir = False
                if same_dir:
                    rt_src_idx = idx_prev
                    break

            if rt_src_idx is None:
                cpp_seed = int(
                    rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64)
                )
                src_pos_f32 = tx_positions[tx].astype(np.float32)
                if s_dir is None:
                    rt_res = self._cpp_geometry.ray_tracing(
                        src_pos_f32,
                        mic_specs,
                        self._rt_n_rays,
                        self._rt_params,
                        self._num_threads,
                        cpp_seed,
                    )
                else:
                    src_dirs, src_energies = s_dir.sample_rays(self._rt_n_rays)
                    src_dirs_f32 = np.ascontiguousarray(src_dirs, dtype=np.float32)
                    src_energies_arr = np.asarray(src_energies, dtype=np.float32)
                    if src_energies_arr.ndim == 1:
                        src_energies_arr = src_energies_arr[:, None]
                    if src_energies_arr.shape[1] not in (1, self._n_bands):
                        raise ValueError(
                            f"Source channel {tx} directivity returned "
                            f"{src_energies_arr.shape[1]} frequency bands, "
                            f"which is incompatible with the room's "
                            f"{self._n_bands} band(s). Use multi-band wall "
                            "materials or matching octave-band settings."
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
                rt_src_idx = len(cached_src_rt)
                cached_src_rt.append((u_s, s_dir))
                rt_src_positions.append(tx_positions[tx])
                per_group_hists = []
                for g_idx, grp in enumerate(rt_groups):
                    if umics_inside[grp["u_m"]]:
                        per_group_hists.append(
                            MarginalRTHistogram(
                                band_hist=rt_res.band_histograms[g_idx],
                                dir_hist=rt_res.dir_histograms[g_idx],
                            )
                        )
                    else:
                        per_group_hists.append(
                            MarginalRTHistogram(
                                band_hist=np.zeros(
                                    (self._n_bands, 0), dtype=np.float32
                                ),
                                dir_hist=np.zeros(
                                    (mic_specs[g_idx].n_dirs, 0), dtype=np.float32
                                ),
                            )
                        )
                rt_group_histograms.append(per_group_hists)

            tx_to_rt_src.append(rt_src_idx)

        # Stage 3 RT synthesis
        c = self._medium.speed_of_sound
        vol = self._geometry.volume
        n_rt_srcs = len(cached_src_rt)
        rt_by_rx_rtsrc: List[List[Optional[np.ndarray]]] = [
            [None] * n_rt_srcs for _ in range(n_rx)
        ]
        rt_jobs = [
            (g_idx, rs_idx)
            for g_idx in range(len(rt_groups))
            for rs_idx in range(n_rt_srcs)
        ]
        n_rt_jobs = len(rt_jobs)
        job_seeds = rng.integers(
            0, np.iinfo(np.uint64).max, size=n_rt_jobs, dtype=np.uint64
        )
        total_rt_bins = sum(
            rt_group_histograms[rs_idx][g_idx].band_hist.shape[1]
            for g_idx, rs_idx in rt_jobs
        )
        rt_workers = (
            min(self._num_threads, n_rt_jobs)
            if (self._num_threads > 1 and n_rt_jobs > 1 and total_rt_bins > 0)
            else 1
        )
        rt_inner_threads = (
            max(1, self._num_threads // rt_workers)
            if rt_workers > 1
            else self._num_threads
        )

        def _run_rt_job(job_idx: int):
            g_idx, rs_idx = rt_jobs[job_idx]
            grp = rt_groups[g_idx]
            mic_pos = unique_mic_positions[grp["u_m"]]
            t0 = float(np.linalg.norm(rt_src_positions[rs_idx] - mic_pos) / c)
            job_rng = np.random.default_rng(int(job_seeds[job_idx]))
            grp_rirs = compute_rt_rirs_group(
                t0,
                rt_group_histograms[rs_idx][g_idx],
                grp["dir_responses"],
                self._rt_hist_bin_size,
                self._rt_hist_bin_size_samples,
                vol,
                fdl,
                c,
                self._fs,
                self._octave_bands,
                air_abs_coeffs=self._air_abs_coeffs,
                rng=job_rng,
                num_threads=rt_inner_threads,
            )
            return g_idx, rs_idx, grp_rirs

        if rt_workers > 1:
            created_pool = stage3_pool is None
            if created_pool:
                stage3_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self._num_threads
                )
            try:
                rt_outputs = list(stage3_pool.map(_run_rt_job, range(n_rt_jobs)))
            except Exception:
                if created_pool and stage3_pool is not None:
                    stage3_pool.shutdown(wait=True)
                raise
        else:
            rt_outputs = [_run_rt_job(j) for j in range(n_rt_jobs)]

        for g_idx, rs_idx, grp_rirs in rt_outputs:
            for rx_idx, ir_rt in zip(rt_groups[g_idx]["rx_indices"], grp_rirs):
                rt_by_rx_rtsrc[rx_idx][rs_idx] = ir_rt

        rt_by_rx_tx = [
            [rt_by_rx_rtsrc[rx][tx_to_rt_src[tx]] for tx in range(n_tx)]
            for rx in range(n_rx)
        ]
        return rt_by_rx_tx, stage3_pool

    def _compute_rt_anchor_rirs(
        self,
        src_tuple: Tuple[Source, ...],
        mic_tuple: Tuple[Microphone, ...],
        anchor_times: np.ndarray,
        duration: float,
        seed: SeedLike,
    ) -> Tuple[np.ndarray, ...]:
        """
        Synthesize zero-latency (``fdl=0``) RT RIR tensors ``(n_rx, n_tx, L_a)``
        at each coarse anchor timestamp ``t_a`` for dynamic equal-power crossfading.
        """
        rng = _resolve_rng(seed)
        n_anchors = int(anchor_times.shape[0])
        anchor_seeds = rng.integers(
            0, np.iinfo(np.uint64).max, size=n_anchors, dtype=np.uint64
        )
        anchor_rirs: List[np.ndarray] = []
        prev_pose_key = None
        pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        try:
            for a_idx in range(n_anchors):
                t_a = np.array([float(anchor_times[a_idx])], dtype=np.float64)
                anchor_rng = np.random.default_rng(int(anchor_seeds[a_idx]))
                rot_dir_cache = {}
                pose_parts: List[bytes] = []

                def _get_rotated_dir(d, rot_mat):
                    if d is None:
                        return None
                    key = (id(d), (rot_mat + 0.0).tobytes())
                    cached = rot_dir_cache.get(key)
                    if cached is None:
                        cached = rotate_directivity_for_anchor(d, rot_mat)
                        rot_dir_cache[key] = cached
                    return cached

                tx_positions: List[np.ndarray] = []
                tx_dirs: List[Optional[object]] = []
                unique_src_positions: List[np.ndarray] = []
                src_pos_to_uidx = {}
                tx_to_usrc: List[int] = []
                for s in src_tuple:
                    pos = _eval_pos_clamped(s, t_a, max_time=duration)[0]
                    rot = _eval_rot_clamped(s, t_a, max_time=duration)[0]
                    p_bytes = (pos + 0.0).tobytes()
                    pose_parts.append(p_bytes)
                    if any(_is_directional_directivity(d) for d in s.directivities):
                        pose_parts.append((rot + 0.0).tobytes())
                    u_s = src_pos_to_uidx.get(p_bytes)
                    if u_s is None:
                        u_s = len(unique_src_positions)
                        src_pos_to_uidx[p_bytes] = u_s
                        unique_src_positions.append(pos)
                    for d in s.directivities:
                        tx_positions.append(pos)
                        tx_dirs.append(_get_rotated_dir(d, rot))
                        tx_to_usrc.append(u_s)

                unique_mic_positions: List[np.ndarray] = []
                mic_pos_to_uidx = {}
                rx_dirs: List[Optional[object]] = []
                rx_to_umic: List[int] = []
                for m in mic_tuple:
                    pos = _eval_pos_clamped(m, t_a, max_time=duration)[0]
                    rot = _eval_rot_clamped(m, t_a, max_time=duration)[0]
                    p_bytes = (pos + 0.0).tobytes()
                    pose_parts.append(p_bytes)
                    if any(_is_directional_directivity(d) for d in m.directivities):
                        pose_parts.append((rot + 0.0).tobytes())
                    u_m = mic_pos_to_uidx.get(p_bytes)
                    if u_m is None:
                        u_m = len(unique_mic_positions)
                        mic_pos_to_uidx[p_bytes] = u_m
                        unique_mic_positions.append(pos)
                    for d in m.directivities:
                        rx_dirs.append(_get_rotated_dir(d, rot))
                        rx_to_umic.append(u_m)

                # Reuse the previous anchor's RIR tensor when all transducer
                # poses are identical across a stationary hold (no extra ray
                # tracing, and `_render_rt_anchors` holds weight=1.0 cleanly).
                pose_key = tuple(pose_parts)
                if prev_pose_key is not None and pose_key == prev_pose_key:
                    anchor_rirs.append(anchor_rirs[-1])
                    continue
                prev_pose_key = pose_key

                umic_locs_f64 = np.vstack(unique_mic_positions)
                umic_locs_f32 = np.ascontiguousarray(umic_locs_f64, dtype=np.float32)
                umics_inside = np.array(
                    [
                        self._cpp_geometry.contains(umic_locs_f32[u], True)
                        for u in range(len(unique_mic_positions))
                    ],
                    dtype=bool,
                )

                rt_by_rx_tx, pool = self._run_rt_stage(
                    tx_positions=tx_positions,
                    tx_dirs=tx_dirs,
                    tx_to_usrc=tx_to_usrc,
                    unique_mic_positions=unique_mic_positions,
                    umic_locs_f32=umic_locs_f32,
                    umics_inside=umics_inside,
                    rx_dirs=rx_dirs,
                    rx_to_umic=rx_to_umic,
                    rng=anchor_rng,
                    fdl=0,
                    stage3_pool=pool,
                )

                packed, _ = _pack_rirs(rt_by_rx_tx)
                packed = np.ascontiguousarray(packed, dtype=np.float64)
                packed.setflags(write=False)
                anchor_rirs.append(packed)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        return tuple(anchor_rirs)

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
        for s_idx, src in enumerate(src_tuple):
            if src.is_moving:
                raise TypeError(
                    f"Source {s_idx} has a Trajectory position. `compute_rir()` "
                    "only supports static transducers; use `compute_dynamic()` instead."
                )
        for m_idx, mic in enumerate(mic_tuple):
            if mic.is_moving:
                raise TypeError(
                    f"Microphone {m_idx} has a Trajectory position. `compute_rir()` "
                    "only supports static transducers; use `compute_dynamic()` instead."
                )
        source_channel_counts = tuple(s.n_channels for s in src_tuple)
        mic_channel_counts = tuple(m.n_channels for m in mic_tuple)

        # Validate that all sources lie inside the room (reusing compiled C++ Geometry).
        if not self._geometry.is_anechoic:
            for s_idx, src in enumerate(src_tuple):
                if not self._cpp_geometry.contains(
                    src.position.astype(np.float32), True
                ):
                    raise ValueError(
                        f"Source {s_idx} at {src.position.tolist()} is outside the room."
                    )

        # Flatten multi-directivity transducers into per-channel lists while
        # deduplicating unique 3D positions so co-located channels share ISM
        # geometry and RT ray-tracing passes.
        tx_positions: List[np.ndarray] = []
        tx_dirs = []
        tx_to_usrc: List[int] = []
        unique_src_positions: List[np.ndarray] = []
        src_pos_to_u = {}
        for src in src_tuple:
            pos = src.position
            key = (float(pos[0]), float(pos[1]), float(pos[2]))
            u_s = src_pos_to_u.get(key)
            if u_s is None:
                u_s = len(unique_src_positions)
                src_pos_to_u[key] = u_s
                unique_src_positions.append(pos)
            for d in src.directivities:
                tx_positions.append(pos)
                tx_dirs.append(d)
                tx_to_usrc.append(u_s)

        rx_positions: List[np.ndarray] = []
        rx_dirs = []
        rx_to_umic: List[int] = []
        unique_mic_positions: List[np.ndarray] = []
        mic_pos_to_u = {}
        for mic in mic_tuple:
            pos = mic.position
            key = (float(pos[0]), float(pos[1]), float(pos[2]))
            u_m = mic_pos_to_u.get(key)
            if u_m is None:
                u_m = len(unique_mic_positions)
                mic_pos_to_u[key] = u_m
                unique_mic_positions.append(pos)
            for d in mic.directivities:
                rx_positions.append(pos)
                rx_dirs.append(d)
                rx_to_umic.append(u_m)

        n_tx = len(tx_positions)
        n_rx = len(rx_positions)
        n_umics = len(unique_mic_positions)

        rng = (
            seed
            if isinstance(seed, np.random.Generator)
            else np.random.default_rng(seed)
        )

        rx_locs_f64 = np.vstack(rx_positions)  # (n_rx, 3)
        umic_locs_f64 = np.vstack(unique_mic_positions)  # (U_m, 3)
        umic_locs_f32 = np.ascontiguousarray(umic_locs_f64, dtype=np.float32)
        rx_to_umic_arr = np.asarray(rx_to_umic, dtype=np.intp)

        if self._geometry.is_anechoic:
            umics_inside = np.ones(n_umics, dtype=bool)
        else:
            umics_inside = np.array(
                [
                    self._cpp_geometry.contains(umic_locs_f32[u], True)
                    for u in range(n_umics)
                ],
                dtype=bool,
            )

        # --- Stage 1: ISM geometry (deduplicated per unique source & mic position) ---
        ism_data = None
        ism_paths_list: Optional[List[ISMPaths]] = None
        if self._ism is not None:
            ism_data = []
            unique_ism_paths: Optional[List[ISMPaths]] = [] if return_paths else None
            need_expand = n_umics != n_rx
            for src_pos in unique_src_positions:
                images, damping, vis_mics, src_dirs_m3n, paths = (
                    self._run_ism_for_source(
                        src_pos,
                        umic_locs_f64,
                        umic_locs_f32,
                        umics_inside,
                        rng,
                        return_paths=return_paths,
                        rx_to_umic=rx_to_umic_arr if need_expand else None,
                        all_rx_locs_f64=rx_locs_f64 if need_expand else None,
                    )
                )
                ism_data.append((images, damping, vis_mics, src_dirs_m3n))
                if return_paths:
                    unique_ism_paths.append(paths)
            if return_paths:
                ism_paths_list = [unique_ism_paths[u] for u in tx_to_usrc]

        # --- Stage 2 & 3: Ray tracing histograms + RIR synthesis ---
        c = self._medium.speed_of_sound
        fdl = self._rir.frac_delay_length
        lut_gran = self._rir.sinc_lut_granularity

        stage3_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        try:
            rt_by_rx_tx: Optional[List[List[np.ndarray]]] = None
            if self._rt is not None:
                rt_by_rx_tx, stage3_pool = self._run_rt_stage(
                    tx_positions=tx_positions,
                    tx_dirs=tx_dirs,
                    tx_to_usrc=tx_to_usrc,
                    unique_mic_positions=unique_mic_positions,
                    umic_locs_f32=umic_locs_f32,
                    umics_inside=umics_inside,
                    rx_dirs=rx_dirs,
                    rx_to_umic=rx_to_umic,
                    rng=rng,
                    fdl=fdl,
                    stage3_pool=stage3_pool,
                )

            rir_grid: List[List[np.ndarray]] = [[None] * n_tx for _ in range(n_rx)]
            ism_grid: Optional[List[List[np.ndarray]]] = (
                [[None] * n_tx for _ in range(n_rx)]
                if (return_components and self._ism is not None)
                else None
            )
            rt_grid: Optional[List[List[np.ndarray]]] = (
                [[None] * n_tx for _ in range(n_rx)]
                if (return_components and self._rt is not None)
                else None
            )

            pairs = [(rx, tx) for rx in range(n_rx) for tx in range(n_tx)]
            n_pairs = len(pairs)
            use_pair_pool = False
            if self._num_threads > 1 and n_pairs > 1:
                if self._ism is not None:
                    max_n_img = max(
                        (d[0].shape[1] for d in ism_data),
                        default=0,
                    )
                    has_ir_dir = any(
                        d is not None and d.is_impulse_response
                        for d in (*rx_dirs, *tx_dirs)
                    )
                    if (
                        (has_ir_dir and n_pairs * max_n_img >= 64)
                        or (
                            self._n_bands > 1
                            and n_pairs * max_n_img * self._n_bands >= 256
                        )
                        or (n_pairs * max_n_img >= 4096)
                    ):
                        use_pair_pool = True
                if (
                    not use_pair_pool
                    and self._rt is not None
                    and self._hpf_sos is not None
                ):
                    max_rt_len = max(
                        (
                            rt_by_rx_tx[rx][tx].shape[0]
                            for rx in range(n_rx)
                            for tx in range(n_tx)
                        ),
                        default=0,
                    )
                    if n_pairs * max_rt_len >= 32768:
                        use_pair_pool = True

            pair_workers = min(self._num_threads, n_pairs) if use_pair_pool else 1
            pair_inner_threads = (
                max(1, self._num_threads // pair_workers)
                if pair_workers > 1
                else self._num_threads
            )

            def _synth_pair(pair_idx: int):
                rx, tx = pairs[pair_idx]
                u_m = rx_to_umic[rx]
                mic_pos = rx_positions[rx]
                mic_dir = rx_dirs[rx]
                parts = []
                ir_ism = None
                ir_rt = None

                if self._ism is not None:
                    images, damping, vis_mics, src_dirs_m3n = ism_data[tx_to_usrc[tx]]
                    src_view = SimpleNamespace(
                        images=images,
                        damping=damping,
                        directivity=tx_dirs[tx],
                    )
                    ir_ism = compute_ism_rir(
                        src_view,
                        mic_pos,
                        mic_dir,
                        src_dirs_m3n[u_m, :, :],
                        vis_mics[u_m, :],
                        fdl,
                        c,
                        self._fs,
                        self._octave_bands,
                        min_phase=self._rir.min_phase,
                        air_abs_coeffs=self._air_abs_coeffs,
                        sinc_lut_granularity=lut_gran,
                        num_threads=pair_inner_threads,
                    )
                    parts.append(ir_ism)

                if self._rt is not None:
                    ir_rt = rt_by_rx_tx[rx][tx]
                    parts.append(ir_rt)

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

                return rx, tx, rir, ir_ism, ir_rt

            if pair_workers > 1:
                if stage3_pool is None:
                    stage3_pool = concurrent.futures.ThreadPoolExecutor(
                        max_workers=pair_workers
                    )
                pair_outputs = list(stage3_pool.map(_synth_pair, range(n_pairs)))
            else:
                pair_outputs = [_synth_pair(p) for p in range(n_pairs)]
        finally:
            if stage3_pool is not None:
                stage3_pool.shutdown(wait=True)

        for rx, tx, rir, ir_ism, ir_rt in pair_outputs:
            rir_grid[rx][tx] = rir
            if ism_grid is not None:
                ism_grid[rx][tx] = ir_ism
            if rt_grid is not None:
                rt_grid[rx][tx] = ir_rt

        rirs, lengths = _pack_rirs(rir_grid)

        ism_rirs = None
        if ism_grid is not None:
            ism_rirs, _ = _pack_rirs(ism_grid, min_len=rirs.shape[2])

        rt_rirs = None
        if rt_grid is not None:
            rt_rirs, _ = _pack_rirs(rt_grid, min_len=rirs.shape[2])

        has_dir_mics = any(_is_directional_directivity(d) for d in rx_dirs)

        return RIRResult(
            rirs=rirs,
            lengths=lengths,
            fs=self._fs,
            ism_rirs=ism_rirs,
            rt_rirs=rt_rirs,
            ism_paths=ism_paths_list,
            mic_positions=rx_locs_f64.copy(),
            speed_of_sound=self._medium.speed_of_sound,
            has_directional_mics=has_dir_mics,
            mic_channel_counts=mic_channel_counts,
            source_channel_counts=source_channel_counts,
        )

    def compute_dynamic(
        self,
        sources: SourcesInput,
        mics: MicrophonesInput,
        duration: Optional[float] = None,
        *,
        dynamic: Optional[DynamicConfig] = None,
        seed: SeedLike = None,
    ) -> DynamicResult:
        r"""
        Compute a signal-independent dynamic (moving source / receiver)
        acoustic scene using continuous retarded-time ISM path tracking and
        the C++ Variable Delay Line (VDL) renderer.

        Parameters
        ----------
        sources : Source, Trajectory, sequence, or array_like
            Static and/or moving sources (freely mixable).
        mics : Microphone, Trajectory, sequence, or array_like
            Static and/or moving microphones (freely mixable).
        duration : float, optional
            Active simulation window duration in seconds. When ``None``,
            inferred from the maximum ``t_end`` across all ``Trajectory``
            inputs (required if all transducers are static).
        dynamic : DynamicConfig, optional
            Optional per-call override of :py:class:`DynamicConfig`.
        seed : SeedLike, optional
            Explicit seed or ``np.random.Generator`` for stochastic dynamic RT
            anchor synthesis (unused when ``rt=None``).

        Returns
        -------
        DynamicResult

        Notes
        -----
        When ray tracing is enabled, coarse spatial/angular RT anchors are
        crossfaded with an equal-power (:math:`\cos/\sin`) envelope designed
        for uncorrelated diffuse late reverberation in hybrid ISM + RT mode.
        Running in RT-only mode (``ism=None``) does not model coherent
        direct-path Doppler shifts, and rotating-in-place direct arrivals can
        interfere across equal-power crossfades; enable at least
        ``ISMConfig(max_order=0)`` whenever accurate moving direct-sound
        propagation is required.
        """
        if self._ism is None and self._rt is None:
            raise ValueError(
                "At least one of `ism` or `rt` must be enabled for compute_dynamic()."
            )

        dyn_cfg = self._dynamic if dynamic is None else dynamic
        if not isinstance(dyn_cfg, DynamicConfig):
            raise TypeError(
                f"`dynamic` must be a DynamicConfig instance or None (got {type(dyn_cfg).__name__})."
            )

        src_tuple = normalize_sources(sources)
        mic_tuple = normalize_microphones(mics)

        if duration is None:
            traj_ends = [
                obj.position.t_end for obj in (*src_tuple, *mic_tuple) if obj.is_moving
            ]
            if not traj_ends:
                raise ValueError(
                    "`duration` must be provided explicitly when all sources and "
                    "microphones are static."
                )
            dur = float(max(traj_ends))
        else:
            if isinstance(duration, (bool, np.bool_)):
                raise TypeError("`duration` must be a real number (got bool).")
            dur = float(duration)
        if not math.isfinite(dur) or dur <= 0.0:
            raise ValueError(f"`duration` must be finite and > 0 (got {dur}).")

        # Validate source keyframes within the active window [0, duration] lie inside the room.
        if not self._geometry.is_anechoic:
            for s_idx, src in enumerate(src_tuple):
                if src.is_moving:
                    kf_times = src.position.times
                    pts = np.asarray(src.position.positions, dtype=np.float32)
                    for k_idx in range(pts.shape[0]):
                        if float(kf_times[k_idx]) > dur:
                            continue
                        if not self._cpp_geometry.contains(pts[k_idx], True):
                            raise ValueError(
                                f"Source {s_idx} trajectory keyframe {k_idx} at "
                                f"{pts[k_idx].tolist()} is outside the room."
                            )
                else:
                    if not self._cpp_geometry.contains(
                        src.position.astype(np.float32), True
                    ):
                        raise ValueError(
                            f"Source {s_idx} at {src.position.tolist()} is outside the room."
                        )

        if self._ism is not None and self._ism.use_rand_ism:
            warnings.warn(
                "ISMConfig.use_rand_ism=True is ignored by compute_dynamic(); "
                "deterministic image source tracking is used instead.",
                UserWarning,
                stacklevel=2,
            )

        rt_anchor_synth_fn = None
        if self._rt is not None and not self._geometry.is_anechoic:

            def _synth_rt_anchors(anchor_times: np.ndarray) -> Tuple[np.ndarray, ...]:
                return self._compute_rt_anchor_rirs(
                    src_tuple, mic_tuple, anchor_times, dur, seed
                )

            rt_anchor_synth_fn = _synth_rt_anchors

        return build_dynamic_ism_scene(
            geometry=self._geometry,
            cpp_geometry=self._cpp_geometry,
            fs=self._fs,
            c=self._medium.speed_of_sound,
            n_bands=self._n_bands,
            octave_bands=self._octave_bands,
            air_abs_coeffs=self._air_abs_coeffs,
            min_phase=self._rir.min_phase,
            max_order=(None if self._ism is None else self._ism.max_order),
            is_hybrid=(self._rt is not None and self._ism is not None),
            hpf_sos=self._hpf_sos,
            sources=src_tuple,
            mics=mic_tuple,
            duration=dur,
            dynamic_config=dyn_cfg,
            num_threads=self._num_threads,
            rt_anchor_synth_fn=rt_anchor_synth_fn,
        )


def compute_dynamic(
    geometry: RoomGeometry,
    sources: SourcesInput,
    mics: MicrophonesInput,
    duration: Optional[float] = None,
    *,
    fs: Union[int, float] = 16000,
    medium: Optional[Medium] = None,
    ism: Optional[ISMConfig] = ISMConfig(),
    rt: Optional[RayTracingConfig] = None,
    rir: Optional[RIRConfig] = None,
    dynamic: Optional[DynamicConfig] = None,
    num_threads: Optional[int] = None,
    seed: SeedLike = None,
) -> DynamicResult:
    """One-line functional shortcut for :py:meth:`Simulator.compute_dynamic`."""
    sim = Simulator(
        geometry,
        fs=fs,
        medium=medium,
        ism=ism,
        rt=rt,
        rir=rir,
        dynamic=dynamic,
        num_threads=num_threads,
    )
    return sim.compute_dynamic(sources, mics, duration=duration, seed=seed)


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
