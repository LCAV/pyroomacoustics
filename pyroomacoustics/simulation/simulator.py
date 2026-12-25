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
import inspect
import math
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .. import libroom
from ..acoustics import AntoniOctaveFilterBank
from ..directivities import (
    AmbisonicsDecoder,
    MeasuredDirectivity,
    RealSphericalHarmonicsDirectivity,
    compute_magls_decoder,
    real_sh_rotation_matrix,
)
from ..directivities.harmonics import get_mn_in_acn_order
from ..doa import fibonacci_spherical_sampling
from ..parameters import get_num_threads
from ..utilities import design_highpass_filter_sos
from .config import DynamicConfig, ISMConfig, RayTracingConfig, RIRConfig, SeedLike
from .dynamic import (
    DynamicResult,
    _DynamicHOARTData,
    _eval_pos_clamped,
    _eval_rot_clamped,
    build_dynamic_ism_scene,
    rotate_directivity_for_anchor,
)
from .geometry import AnechoicGeometry, RoomGeometry
from .ism import compute_ism_rir
from .medium import Medium
from .noise import _is_directional_directivity, _resolve_rng
from .result import ISMPaths, RIRResult, _apply_zero_phase_hpf
from .rt import MarginalRTHistogram, compute_rt_rirs_group
from .transducers import (
    Microphone,
    MicrophonesInput,
    Source,
    SourcesInput,
    normalize_microphones,
    normalize_sources,
)


@dataclass(frozen=True)
class _RTMicGroup:
    """Co-located receiver channel group sharing one C++ MicSpec3D and histogram."""

    u_m: int
    rx_indices: List[int]
    dir_responses: List[dict]


@dataclass(frozen=True)
class _FlattenedChannels:
    """Flattened transducer channels with deduplicated unique 3D positions."""

    positions: List[np.ndarray]
    dirs: List[Optional[object]]
    ch_to_unique: List[int]
    unique_positions: List[np.ndarray]
    pose_parts: Tuple[bytes, ...]


def _flatten_transducer_channels(
    objs: Sequence[Union[Source, Microphone]],
    *,
    t_eval: Optional[np.ndarray] = None,
    duration: Optional[float] = None,
    rot_dir_cache: Optional[Dict[Tuple[int, bytes], object]] = None,
) -> _FlattenedChannels:
    """
    Flatten multi-directivity ``Source`` or ``Microphone`` objects into
    per-channel lists while deduplicating unique 3D positions.

    When ``t_eval`` is provided (frozen dynamic RT anchor), positions and
    rotations are evaluated at ``t_eval`` and directivities are rotated via
    ``rotate_directivity_for_anchor`` with per-anchor memoization.
    """
    ch_positions: List[np.ndarray] = []
    ch_dirs: List[Optional[object]] = []
    ch_to_unique: List[int] = []
    unique_positions: List[np.ndarray] = []
    pos_to_uidx: Dict[bytes, int] = {}
    pose_parts: List[bytes] = []

    for obj in objs:
        if t_eval is None:
            pos = obj.position
            rot = None
        else:
            pos = _eval_pos_clamped(obj, t_eval, max_time=duration)[0]
            rot = _eval_rot_clamped(obj, t_eval, max_time=duration)[0]

        p_bytes = (np.asarray(pos, dtype=np.float64) + 0.0).tobytes()
        if t_eval is not None:
            pose_parts.append(p_bytes)
            if any(_is_directional_directivity(d) for d in obj.directivities):
                assert rot is not None
                pose_parts.append((rot + 0.0).tobytes())

        u_idx = pos_to_uidx.get(p_bytes)
        if u_idx is None:
            u_idx = len(unique_positions)
            pos_to_uidx[p_bytes] = u_idx
            unique_positions.append(pos)

        for d in obj.directivities:
            ch_positions.append(pos)
            if rot is None or d is None:
                ch_dirs.append(d)
            elif rot_dir_cache is not None:
                r_key = (id(d), (rot + 0.0).tobytes())
                cached = rot_dir_cache.get(r_key)
                if cached is None:
                    cached = rotate_directivity_for_anchor(d, rot)
                    rot_dir_cache[r_key] = cached
                ch_dirs.append(cached)
            else:
                ch_dirs.append(rotate_directivity_for_anchor(d, rot))
            ch_to_unique.append(u_idx)

    return _FlattenedChannels(
        positions=ch_positions,
        dirs=ch_dirs,
        ch_to_unique=ch_to_unique,
        unique_positions=unique_positions,
        pose_parts=tuple(pose_parts),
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


def _sample_source_rays(directivity, n_rays: int, octave_bands):
    """Call ``directivity.sample_rays``, passing ``octave_bands`` when supported."""
    try:
        params = inspect.signature(directivity.sample_rays).parameters
        accepts_oct = "octave_bands" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_oct = False

    if octave_bands is not None and accepts_oct:
        return directivity.sample_rays(n_rays, octave_bands=octave_bands)
    return directivity.sample_rays(n_rays)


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
        self._octave_bands = self._rir.build_octave_bands(self._fs)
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

    def _mics_inside(self, umic_locs_f32: np.ndarray) -> np.ndarray:
        """Return boolean mask of unique microphone positions lying inside the room."""
        n_umics = umic_locs_f32.shape[0]
        if self._geometry.is_anechoic:
            return np.ones(n_umics, dtype=bool)
        return np.array(
            [
                self._cpp_geometry.contains(umic_locs_f32[u], True)
                for u in range(n_umics)
            ],
            dtype=bool,
        )

    def _build_rt_mic_groups(
        self,
        umic_locs_f32: np.ndarray,
        rx_dirs: List[Optional[object]],
        rx_to_umic: List[int],
        *,
        min_n_dirs: Optional[int] = None,
    ) -> Tuple[List[libroom.MicSpec3D], List[_RTMicGroup]]:
        """
        Group co-located receiver channels into C++ ``MicSpec3D`` specs sharing
        one directional histogram per ``(position, grid, orientation)`` group
        so co-located binaural/FOA/HOA channels share stochastic RT draws.
        """
        n_umics = umic_locs_f32.shape[0]
        umic_rx_indices: List[List[int]] = [[] for _ in range(n_umics)]
        for rx_idx, u_m in enumerate(rx_to_umic):
            umic_rx_indices[u_m].append(rx_idx)

        mic_specs: List[libroom.MicSpec3D] = []
        rt_groups: List[_RTMicGroup] = []
        local_dir_grids: Dict[Tuple, libroom.DirectionGrid] = {}
        max_rt_dirs = self._rt.receiver_n_directions

        default_dv = self._rt_default_mic_dirs
        default_grid = self._rt_default_dir_grid
        if min_n_dirs is not None and default_dv.shape[0] < int(min_n_dirs):
            default_dv = np.ascontiguousarray(
                fibonacci_spherical_sampling(n_points=int(min_n_dirs)).T,
                dtype=np.float64,
            )
            default_grid = libroom.DirectionGrid(
                np.ascontiguousarray(default_dv, dtype=np.float32)
            )

        for u_m in range(n_umics):
            pos_f32 = umic_locs_f32[u_m]
            dir_grid_groups = []
            grid_key_to_idx = {}
            omni_rxs: List[int] = []

            for rx_idx in umic_rx_indices[u_m]:
                d = rx_dirs[rx_idx]
                if not _is_directional_directivity(d):
                    omni_rxs.append(rx_idx)
                    continue
                if isinstance(d, MeasuredDirectivity) and d.n_directions <= max_rt_dirs:
                    local_f32 = np.ascontiguousarray(d._local_dirs, dtype=np.float32)
                    l_key = (local_f32.shape, (local_f32 + np.float32(0.0)).tobytes())
                    c_grid = local_dir_grids.get(l_key)
                    if c_grid is None:
                        c_grid = libroom.DirectionGrid(local_f32)
                        local_dir_grids[l_key] = c_grid
                    inv_rot = np.ascontiguousarray(
                        d._orientation._rot_matrix.T, dtype=np.float32
                    )
                    g_key = (
                        "measured",
                        l_key,
                        (inv_rot + np.float32(0.0)).tobytes(),
                    )
                    dv = None  # native measured group maps 1:1 to d._irs
                else:
                    dv = default_dv
                    c_grid = default_grid
                    inv_rot = None
                    g_key = ("default",)

                g_idx = grid_key_to_idx.get(g_key)
                if g_idx is None:
                    grid_key_to_idx[g_key] = len(dir_grid_groups)
                    dir_grid_groups.append((dv, c_grid, inv_rot, [rx_idx]))
                else:
                    dir_grid_groups[g_idx][3].append(rx_idx)

            if not dir_grid_groups:
                mic_specs.append(libroom.MicSpec3D(pos_f32))
                dir_resps = [
                    {
                        "response": np.full(
                            1,
                            1.0 if rx_dirs[i] is None else float(rx_dirs[i]._gain),
                            dtype=np.float64,
                        ),
                        "is_impulse_response": False,
                    }
                    for i in omni_rxs
                ]
                rt_groups.append(_RTMicGroup(u_m, omni_rxs, dir_resps))
                continue

            # Co-located omni channels (e.g. FOA W) share the first directional grid.
            if omni_rxs:
                dv0, g0, r0, rxs0 = dir_grid_groups[0]
                dir_grid_groups[0] = (dv0, g0, r0, sorted(rxs0 + omni_rxs))

            for dv, c_grid, inv_rot, grp_rxs in dir_grid_groups:
                spec = (
                    libroom.MicSpec3D(pos_f32, c_grid)
                    if inv_rot is None
                    else libroom.MicSpec3D(pos_f32, c_grid, inv_rot)
                )
                mic_specs.append(spec)
                n_grp_dirs = c_grid.n_dirs
                dir_resps = []
                for rx_idx in grp_rxs:
                    d = rx_dirs[rx_idx]
                    if not _is_directional_directivity(d):
                        gain = 1.0 if d is None else float(d._gain)
                        dir_resps.append(
                            {
                                "response": np.full(n_grp_dirs, gain, dtype=np.float64),
                                "is_impulse_response": False,
                            }
                        )
                    elif dv is None:
                        dir_resps.append(
                            {"response": d._irs, "is_impulse_response": True}
                        )
                    else:
                        dir_resps.append(
                            {
                                "response": d.get_response_cartesian(dv),
                                "is_impulse_response": d.is_impulse_response,
                            }
                        )
                rt_groups.append(_RTMicGroup(u_m, grp_rxs, dir_resps))

        # Order groups by earliest receiver index for deterministic RNG ordering.
        order = sorted(range(len(rt_groups)), key=lambda i: rt_groups[i].rx_indices[0])
        return [mic_specs[i] for i in order], [rt_groups[i] for i in order]

    def _trace_single_rt_source(
        self,
        src_pos: np.ndarray,
        s_dir: Optional[object],
        mic_specs: List[libroom.MicSpec3D],
        cpp_seed: int,
        tx_label: int,
    ):
        """Execute one C++ ``ray_tracing`` pass for a single source across ``mic_specs``."""
        src_pos_f32 = src_pos.astype(np.float32)
        if s_dir is None:
            return self._cpp_geometry.ray_tracing(
                src_pos_f32,
                mic_specs,
                self._rt_n_rays,
                self._rt_params,
                self._num_threads,
                cpp_seed,
            )
        src_dirs, src_energies = _sample_source_rays(
            s_dir, self._rt_n_rays, self._octave_bands
        )
        src_dirs_f32 = np.ascontiguousarray(src_dirs, dtype=np.float32)
        src_energies_arr = np.asarray(src_energies, dtype=np.float32)
        if src_energies_arr.ndim == 1:
            src_energies_arr = src_energies_arr[:, None]
        if src_energies_arr.shape[1] not in (1, self._n_bands):
            raise ValueError(
                f"Source channel {tx_label} directivity returned "
                f"{src_energies_arr.shape[1]} frequency bands, "
                f"which is incompatible with the room's "
                f"{self._n_bands} band(s). Use multi-band wall "
                "materials or matching octave-band settings."
            )
        src_energies_f32 = np.ascontiguousarray(
            np.broadcast_to(src_energies_arr, (self._rt_n_rays, self._n_bands)),
            dtype=np.float32,
        )
        return self._cpp_geometry.ray_tracing(
            src_pos_f32,
            mic_specs,
            src_dirs_f32,
            src_energies_f32,
            self._rt_params,
            self._num_threads,
            cpp_seed,
        )

    def _trace_rt_sources(
        self,
        tx_positions: List[np.ndarray],
        tx_dirs: List[Optional[object]],
        tx_to_usrc: List[int],
        mic_specs: List[libroom.MicSpec3D],
        rt_groups: List[_RTMicGroup],
        umics_inside: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[List[List[MarginalRTHistogram]], List[np.ndarray], List[int]]:
        """
        Execute C++ ray tracing per unique ``(source_pos, source_directivity)``
        pair, returning ``(rt_group_histograms, rt_src_positions, tx_to_rt_src)``.
        """
        rt_group_histograms: List[List[MarginalRTHistogram]] = []
        cached_src_rt: List[Tuple[int, object]] = []
        tx_to_rt_src: List[int] = []
        rt_src_positions: List[np.ndarray] = []

        for tx, s_dir in enumerate(tx_dirs):
            u_s = tx_to_usrc[tx]
            rt_src_idx = None
            for idx_prev, (prev_u_s, prev_dir) in enumerate(cached_src_rt):
                if prev_u_s != u_s:
                    continue
                same_dir = prev_dir is s_dir
                if not same_dir and prev_dir is not None and s_dir is not None:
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
                rt_res = self._trace_single_rt_source(
                    tx_positions[tx], s_dir, mic_specs, cpp_seed, tx
                )

                rt_src_idx = len(cached_src_rt)
                cached_src_rt.append((u_s, s_dir))
                rt_src_positions.append(tx_positions[tx])
                per_group_hists = [
                    (
                        MarginalRTHistogram(
                            band_hist=rt_res.band_histograms[g_idx],
                            dir_hist=rt_res.dir_histograms[g_idx],
                        )
                        if umics_inside[grp.u_m]
                        else MarginalRTHistogram(
                            band_hist=np.zeros((self._n_bands, 0), dtype=np.float32),
                            dir_hist=np.zeros(
                                (mic_specs[g_idx].n_dirs, 0), dtype=np.float32
                            ),
                        )
                    )
                    for g_idx, grp in enumerate(rt_groups)
                ]
                rt_group_histograms.append(per_group_hists)

            tx_to_rt_src.append(rt_src_idx)

        return rt_group_histograms, rt_src_positions, tx_to_rt_src

    def _synthesize_rt_groups(
        self,
        *,
        rt_groups: List[_RTMicGroup],
        rt_group_histograms: List[List[MarginalRTHistogram]],
        rt_src_positions: List[np.ndarray],
        tx_to_rt_src: List[int],
        unique_mic_positions: List[np.ndarray],
        n_rx: int,
        rng: np.random.Generator,
        fdl: int,
        stage3_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None,
    ) -> Tuple[List[List[np.ndarray]], Optional[concurrent.futures.ThreadPoolExecutor]]:
        """Synthesize per-channel RT RIRs from traced histograms across worker threads."""
        c = self._medium.speed_of_sound
        vol = self._geometry.volume
        n_rt_srcs = len(rt_src_positions)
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
            mic_pos = unique_mic_positions[grp.u_m]
            t0 = float(np.linalg.norm(rt_src_positions[rs_idx] - mic_pos) / c)
            job_rng = np.random.default_rng(int(job_seeds[job_idx]))
            grp_rirs = compute_rt_rirs_group(
                t0,
                rt_group_histograms[rs_idx][g_idx],
                grp.dir_responses,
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
            for rx_idx, ir_rt in zip(rt_groups[g_idx].rx_indices, grp_rirs):
                rt_by_rx_rtsrc[rx_idx][rs_idx] = ir_rt

        rt_by_rx_tx = [
            [rt_by_rx_rtsrc[rx][rs] for rs in tx_to_rt_src] for rx in range(n_rx)
        ]
        return rt_by_rx_tx, stage3_pool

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
        mic_specs, rt_groups = self._build_rt_mic_groups(
            umic_locs_f32, rx_dirs, rx_to_umic
        )
        rt_group_histograms, rt_src_positions, tx_to_rt_src = self._trace_rt_sources(
            tx_positions,
            tx_dirs,
            tx_to_usrc,
            mic_specs,
            rt_groups,
            umics_inside,
            rng,
        )
        return self._synthesize_rt_groups(
            rt_groups=rt_groups,
            rt_group_histograms=rt_group_histograms,
            rt_src_positions=rt_src_positions,
            tx_to_rt_src=tx_to_rt_src,
            unique_mic_positions=unique_mic_positions,
            n_rx=len(rx_dirs),
            rng=rng,
            fdl=fdl,
            stage3_pool=stage3_pool,
        )

    def _run_rt_anchors_batched(
        self,
        anchor_specs: List[
            Tuple[_FlattenedChannels, _FlattenedChannels, np.ndarray, np.ndarray]
        ],
        anchor_seeds: np.ndarray,
        rng: np.random.Generator,
        *,
        fdl: int = 0,
        min_n_dirs: Optional[int] = None,
    ) -> List[List[List[np.ndarray]]]:
        """
        Execute RT ray tracing and synthesis across multiple unique anchor
        snapshots, deduplicating static ``(source_pos, source_dir)`` pairs into
        a single C++ ``ray_tracing`` pass across all receiver anchor probes.
        """
        n_unique = len(anchor_specs)
        if n_unique == 0:
            return []

        per_anchor_mic_specs: List[List[libroom.MicSpec3D]] = []
        per_anchor_rt_groups: List[List[_RTMicGroup]] = []
        for _, rx_flat, umic_locs_f32, _ in anchor_specs:
            ms, rgs = self._build_rt_mic_groups(
                umic_locs_f32,
                rx_flat.dirs,
                rx_flat.ch_to_unique,
                min_n_dirs=min_n_dirs,
            )
            per_anchor_mic_specs.append(ms)
            per_anchor_rt_groups.append(rgs)

        # Deduplicate unique (src_pos, src_dir) across ALL anchors so static
        # sources are ray-traced ONCE across all receiver anchor probes.
        global_sources: List[Tuple[bytes, np.ndarray, Optional[object], int]] = []
        gs_to_anchors: List[List[Tuple[int, int]]] = []
        anchor_tx_to_rs: List[List[int]] = []
        anchor_rs_positions: List[List[np.ndarray]] = []
        anchor_histograms: List[List[List[MarginalRTHistogram]]] = []

        for u_idx, (tx_flat, _, _, _) in enumerate(anchor_specs):
            local_gs_to_rs: Dict[int, int] = {}
            tx_to_rs_u: List[int] = []
            rs_pos_u: List[np.ndarray] = []

            for tx, (src_pos, s_dir) in enumerate(zip(tx_flat.positions, tx_flat.dirs)):
                p_bytes = (np.asarray(src_pos, dtype=np.float64) + 0.0).tobytes()
                gs_idx = None
                for g_i, (prev_pb, _, prev_dir, _) in enumerate(global_sources):
                    if prev_pb != p_bytes:
                        continue
                    same_dir = prev_dir is s_dir
                    if not same_dir and prev_dir is not None and s_dir is not None:
                        try:
                            same_dir = bool(prev_dir == s_dir)
                        except Exception:
                            same_dir = False
                    if same_dir:
                        gs_idx = g_i
                        break

                if gs_idx is None:
                    gs_idx = len(global_sources)
                    global_sources.append((p_bytes, src_pos, s_dir, tx))
                    gs_to_anchors.append([])

                local_rs = local_gs_to_rs.get(gs_idx)
                if local_rs is None:
                    local_rs = len(rs_pos_u)
                    local_gs_to_rs[gs_idx] = local_rs
                    rs_pos_u.append(src_pos)
                    gs_to_anchors[gs_idx].append((u_idx, local_rs))

                tx_to_rs_u.append(local_rs)

            anchor_tx_to_rs.append(tx_to_rs_u)
            anchor_rs_positions.append(rs_pos_u)
            anchor_histograms.append([[] for _ in range(len(rs_pos_u))])

        # Trace each unique global source once across all receiver anchor probes.
        for gs_idx, (_, src_pos, s_dir, tx_label) in enumerate(global_sources):
            cpp_seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
            batched_specs: List[libroom.MicSpec3D] = []
            slices: List[Tuple[int, int, int, int]] = []
            for u_idx, local_rs in gs_to_anchors[gs_idx]:
                off = len(batched_specs)
                ms_u = per_anchor_mic_specs[u_idx]
                batched_specs.extend(ms_u)
                slices.append((u_idx, local_rs, off, len(ms_u)))

            rt_res = self._trace_single_rt_source(
                src_pos, s_dir, batched_specs, cpp_seed, tx_label
            )

            for u_idx, local_rs, off, count in slices:
                umics_inside_u = anchor_specs[u_idx][3]
                rt_groups_u = per_anchor_rt_groups[u_idx]
                ms_u = per_anchor_mic_specs[u_idx]
                anchor_histograms[u_idx][local_rs] = [
                    (
                        MarginalRTHistogram(
                            band_hist=rt_res.band_histograms[off + g_idx],
                            dir_hist=rt_res.dir_histograms[off + g_idx],
                        )
                        if umics_inside_u[grp.u_m]
                        else MarginalRTHistogram(
                            band_hist=np.zeros((self._n_bands, 0), dtype=np.float32),
                            dir_hist=np.zeros(
                                (ms_u[g_idx].n_dirs, 0), dtype=np.float32
                            ),
                        )
                    )
                    for g_idx, grp in enumerate(rt_groups_u)
                ]

        # Synthesize per-anchor RT RIRs sharing a single worker pool.
        results: List[List[List[np.ndarray]]] = []
        pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        try:
            for u_idx, (_, rx_flat, _, _) in enumerate(anchor_specs):
                synth_rng = np.random.default_rng(int(anchor_seeds[u_idx]))
                rt_by_rx_tx, pool = self._synthesize_rt_groups(
                    rt_groups=per_anchor_rt_groups[u_idx],
                    rt_group_histograms=anchor_histograms[u_idx],
                    rt_src_positions=anchor_rs_positions[u_idx],
                    tx_to_rt_src=anchor_tx_to_rs[u_idx],
                    unique_mic_positions=rx_flat.unique_positions,
                    n_rx=len(rx_flat.dirs),
                    rng=synth_rng,
                    fdl=fdl,
                    stage3_pool=pool,
                )
                results.append(rt_by_rx_tx)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        return results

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
        Static sources are ray-traced in a single C++ pass across all anchors.
        """
        rng = _resolve_rng(seed)
        n_anchors = int(anchor_times.shape[0])
        anchor_specs: List[
            Tuple[_FlattenedChannels, _FlattenedChannels, np.ndarray, np.ndarray]
        ] = []
        anchor_to_unique: List[int] = []
        prev_pose_key: Optional[Tuple[bytes, ...]] = None

        for a_idx in range(n_anchors):
            t_a = np.array([float(anchor_times[a_idx])], dtype=np.float64)
            rot_dir_cache: Dict[Tuple[int, bytes], object] = {}

            tx_flat = _flatten_transducer_channels(
                src_tuple,
                t_eval=t_a,
                duration=duration,
                rot_dir_cache=rot_dir_cache,
            )
            rx_flat = _flatten_transducer_channels(
                mic_tuple,
                t_eval=t_a,
                duration=duration,
                rot_dir_cache=rot_dir_cache,
            )

            pose_key = tx_flat.pose_parts + rx_flat.pose_parts
            if prev_pose_key is not None and pose_key == prev_pose_key:
                anchor_to_unique.append(len(anchor_specs) - 1)
                continue
            prev_pose_key = pose_key

            umic_locs_f32 = np.ascontiguousarray(
                np.vstack(rx_flat.unique_positions), dtype=np.float32
            )
            umics_inside = self._mics_inside(umic_locs_f32)
            anchor_to_unique.append(len(anchor_specs))
            anchor_specs.append((tx_flat, rx_flat, umic_locs_f32, umics_inside))

        unique_seeds = rng.integers(
            0, np.iinfo(np.uint64).max, size=len(anchor_specs), dtype=np.uint64
        )
        unique_rt_list = self._run_rt_anchors_batched(
            anchor_specs, unique_seeds, rng, fdl=0
        )

        unique_packed: List[np.ndarray] = []
        for rt_by_rx_tx in unique_rt_list:
            packed, _ = _pack_rirs(rt_by_rx_tx)
            packed = np.ascontiguousarray(packed, dtype=np.float64)
            packed.setflags(write=False)
            unique_packed.append(packed)

        return tuple(unique_packed[u] for u in anchor_to_unique)

    def _compute_hoa_rt_data(
        self,
        src_tuple: Tuple[Source, ...],
        mic_tuple: Tuple[Microphone, ...],
        anchor_times: np.ndarray,
        mic_rot_by_obj: List[np.ndarray],
        duration: float,
        hoa_order: int,
        seed: SeedLike,
    ) -> _DynamicHOARTData:
        """
        Synthesize world-frame HOA diffuse RT RIRs at spatial-only anchors,
        precompute control-rate Wigner-D rotation matrices, and build MagLS /
        analytical decoders for every receiver channel.
        """
        rng = _resolve_rng(seed)
        k_hoa = (hoa_order + 1) ** 2
        all_m, all_n = get_mn_in_acn_order(hoa_order)
        canonical_sh_dirs = [
            RealSphericalHarmonicsDirectivity(int(m), int(n))
            for m, n in zip(all_m, all_n)
        ]

        # Per-mic-object metadata: omni-only mics use 1 omni probe (zero HOA overhead);
        # directional mics use K_hoa canonical world-frame SH probes.
        mic_is_dir: List[bool] = []
        mic_rx_slices: List[Tuple[int, int]] = []
        probe_slices: List[Tuple[int, int]] = []
        wigner_d_tracks: List[Optional[np.ndarray]] = []
        decoders: List[AmbisonicsDecoder] = []
        decoder_cache: Dict[Tuple[int, int], AmbisonicsDecoder] = {}

        rx_cursor = 0
        probe_cursor = 0
        c = self._medium.speed_of_sound
        fs_f = float(self._fs)

        for m_idx, mic in enumerate(mic_tuple):
            n_ch = mic.n_channels
            mic_rx_slices.append((rx_cursor, rx_cursor + n_ch))
            rx_cursor += n_ch

            is_dir_m = any(_is_directional_directivity(d) for d in mic.directivities)
            mic_is_dir.append(is_dir_m)

            if not is_dir_m:
                probe_slices.append((probe_cursor, probe_cursor + 1))
                probe_cursor += 1
                wigner_d_tracks.append(None)
                for d in mic.directivities:
                    gain = 1.0 if d is None else float(d._gain)
                    w = np.array([[gain]], dtype=np.float64)
                    w.setflags(write=False)
                    decoders.append(
                        AmbisonicsDecoder(filters=w, order=0, modeling_delay=0)
                    )
            else:
                probe_slices.append((probe_cursor, probe_cursor + k_hoa))
                probe_cursor += k_hoa

                inv_rots = np.swapaxes(mic_rot_by_obj[m_idx], -1, -2)
                if np.allclose(inv_rots, inv_rots[0:1], atol=1e-12):
                    if np.allclose(inv_rots[0], np.eye(3), atol=1e-12):
                        d_track = None
                    else:
                        d_track = np.ascontiguousarray(
                            real_sh_rotation_matrix(hoa_order, inv_rots[0]),
                            dtype=np.float64,
                        )
                        d_track.setflags(write=False)
                else:
                    d_track = np.ascontiguousarray(
                        real_sh_rotation_matrix(hoa_order, inv_rots),
                        dtype=np.float64,
                    )
                    d_track.setflags(write=False)
                wigner_d_tracks.append(d_track)

                for d in mic.directivities:
                    cache_key = (id(d), hoa_order)
                    dec = decoder_cache.get(cache_key)
                    if dec is None:
                        dec = compute_magls_decoder(d, order=hoa_order, fs=fs_f, c=c)
                        decoder_cache[cache_key] = dec
                    decoders.append(dec)

        # Build spatial-only anchor snapshots (ignoring mic rotations).
        n_anchors = int(anchor_times.shape[0])
        anchor_specs: List[
            Tuple[_FlattenedChannels, _FlattenedChannels, np.ndarray, np.ndarray]
        ] = []
        anchor_to_unique: List[int] = []
        prev_pose_key: Optional[Tuple[bytes, ...]] = None

        for a_idx in range(n_anchors):
            t_a = np.array([float(anchor_times[a_idx])], dtype=np.float64)
            rot_dir_cache: Dict[Tuple[int, bytes], object] = {}

            tx_flat = _flatten_transducer_channels(
                src_tuple,
                t_eval=t_a,
                duration=duration,
                rot_dir_cache=rot_dir_cache,
            )

            # Build world-frame probe Microphone list at spatial positions only.
            probe_mics: List[Microphone] = []
            rx_spatial_parts: List[bytes] = []
            for m_idx, mic in enumerate(mic_tuple):
                pos = _eval_pos_clamped(mic, t_a, max_time=duration)[0]
                rx_spatial_parts.append(
                    (np.asarray(pos, dtype=np.float64) + 0.0).tobytes()
                )
                probe_dirs = canonical_sh_dirs if mic_is_dir[m_idx] else [None]
                probe_mics.append(Microphone(pos, directivity=probe_dirs))

            rx_flat = _flatten_transducer_channels(probe_mics)

            pose_key = tx_flat.pose_parts + tuple(rx_spatial_parts)
            if prev_pose_key is not None and pose_key == prev_pose_key:
                anchor_to_unique.append(len(anchor_specs) - 1)
                continue
            prev_pose_key = pose_key

            umic_locs_f32 = np.ascontiguousarray(
                np.vstack(rx_flat.unique_positions), dtype=np.float32
            )
            umics_inside = self._mics_inside(umic_locs_f32)
            anchor_to_unique.append(len(anchor_specs))
            anchor_specs.append((tx_flat, rx_flat, umic_locs_f32, umics_inside))

        unique_seeds = rng.integers(
            0, np.iinfo(np.uint64).max, size=len(anchor_specs), dtype=np.uint64
        )
        min_dirs = 4 * k_hoa if any(mic_is_dir) else None
        unique_rt_list = self._run_rt_anchors_batched(
            anchor_specs, unique_seeds, rng, fdl=0, min_n_dirs=min_dirs
        )

        # Split each unique anchor's packed probe RIRs into per-mic-object arrays.
        n_mics_obj = len(mic_tuple)
        unique_per_mic: List[List[np.ndarray]] = [[] for _ in range(n_mics_obj)]
        for rt_by_rx_tx in unique_rt_list:
            packed, _ = _pack_rirs(rt_by_rx_tx)
            for m_idx in range(n_mics_obj):
                p_lo, p_hi = probe_slices[m_idx]
                arr = np.ascontiguousarray(packed[p_lo:p_hi], dtype=np.float64)
                arr.setflags(write=False)
                unique_per_mic[m_idx].append(arr)

        anchor_hoa_rirs = tuple(
            tuple(unique_per_mic[m_idx][u] for u in anchor_to_unique)
            for m_idx in range(n_mics_obj)
        )
        max_mod_delay = max((d.modeling_delay for d in decoders), default=0)

        return _DynamicHOARTData(
            hoa_order=hoa_order,
            anchor_times=anchor_times,
            anchor_hoa_rirs=anchor_hoa_rirs,
            mic_rx_slices=tuple(mic_rx_slices),
            wigner_d_tracks=tuple(wigner_d_tracks),
            decoders=tuple(decoders),
            max_modeling_delay=max_mod_delay,
        )

    def _should_parallelize_pairs(
        self,
        n_pairs: int,
        ism_data,
        rt_by_rx_tx: Optional[List[List[np.ndarray]]],
        rx_dirs: List[Optional[object]],
        tx_dirs: List[Optional[object]],
    ) -> bool:
        """Heuristic deciding whether per-(rx, tx) RIR synthesis warrants a thread pool."""
        if self._num_threads <= 1 or n_pairs <= 1:
            return False
        if self._ism is not None:
            max_n_img = max((d[0].shape[1] for d in ism_data), default=0)
            has_ir_dir = any(
                d is not None and d.is_impulse_response for d in (*rx_dirs, *tx_dirs)
            )
            if (
                (has_ir_dir and n_pairs * max_n_img >= 64)
                or (self._n_bands > 1 and n_pairs * max_n_img * self._n_bands >= 256)
                or (n_pairs * max_n_img >= 4096)
            ):
                return True
        if self._rt is not None and self._hpf_sos is not None and rt_by_rx_tx:
            max_rt_len = max(
                (r.shape[0] for row in rt_by_rx_tx for r in row), default=0
            )
            if n_pairs * max_rt_len >= 32768:
                return True
        return False

    def _synthesize_rir_pairs(
        self,
        *,
        rx_positions: List[np.ndarray],
        rx_dirs: List[Optional[object]],
        rx_to_umic: List[int],
        tx_dirs: List[Optional[object]],
        tx_to_usrc: List[int],
        ism_data,
        rt_by_rx_tx: Optional[List[List[np.ndarray]]],
        stage3_pool: Optional[concurrent.futures.ThreadPoolExecutor],
    ) -> Tuple[List[Tuple], Optional[concurrent.futures.ThreadPoolExecutor]]:
        """Combine ISM and RT components + HPF for every ``(rx, tx)`` pair."""
        n_rx, n_tx = len(rx_dirs), len(tx_dirs)
        pairs = [(rx, tx) for rx in range(n_rx) for tx in range(n_tx)]
        n_pairs = len(pairs)
        use_pool = self._should_parallelize_pairs(
            n_pairs, ism_data, rt_by_rx_tx, rx_dirs, tx_dirs
        )
        pair_workers = min(self._num_threads, n_pairs) if use_pool else 1
        pair_inner_threads = (
            max(1, self._num_threads // pair_workers)
            if pair_workers > 1
            else self._num_threads
        )
        c = self._medium.speed_of_sound
        fdl = self._rir.frac_delay_length
        lut_gran = self._rir.sinc_lut_granularity

        def _synth_pair(pair_idx: int):
            rx, tx = pairs[pair_idx]
            u_m = rx_to_umic[rx]
            parts = []
            ir_ism = None
            ir_rt = None

            if self._ism is not None:
                images, damping, vis_mics, src_dirs_m3n = ism_data[tx_to_usrc[tx]]
                src_view = SimpleNamespace(
                    images=images, damping=damping, directivity=tx_dirs[tx]
                )
                ir_ism = compute_ism_rir(
                    src_view,
                    rx_positions[rx],
                    rx_dirs[rx],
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
                rir = np.zeros(max(r.shape[0] for r in parts), dtype=np.float64)
                for r in parts:
                    rir[: r.shape[0]] += r

            rir = _apply_zero_phase_hpf(rir, self._hpf_sos)
            return rx, tx, rir, ir_ism, ir_rt

        if pair_workers > 1:
            created_pool = stage3_pool is None
            if created_pool:
                stage3_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=pair_workers
                )
            try:
                pair_outputs = list(stage3_pool.map(_synth_pair, range(n_pairs)))
            except Exception:
                if created_pool and stage3_pool is not None:
                    stage3_pool.shutdown(wait=True)
                raise
        else:
            pair_outputs = [_synth_pair(p) for p in range(n_pairs)]
        return pair_outputs, stage3_pool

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
        tx_flat = _flatten_transducer_channels(src_tuple)
        rx_flat = _flatten_transducer_channels(mic_tuple)
        n_tx = len(tx_flat.positions)
        n_rx = len(rx_flat.positions)
        n_umics = len(rx_flat.unique_positions)

        rng = _resolve_rng(seed)

        rx_locs_f64 = np.vstack(rx_flat.positions)
        umic_locs_f64 = np.vstack(rx_flat.unique_positions)
        umic_locs_f32 = np.ascontiguousarray(umic_locs_f64, dtype=np.float32)
        rx_to_umic_arr = np.asarray(rx_flat.ch_to_unique, dtype=np.intp)
        umics_inside = self._mics_inside(umic_locs_f32)

        # --- Stage 1: ISM geometry (deduplicated per unique source & mic position) ---
        ism_data = None
        ism_paths_list: Optional[List[ISMPaths]] = None
        if self._ism is not None:
            ism_data = []
            unique_ism_paths: Optional[List[ISMPaths]] = [] if return_paths else None
            need_expand = n_umics != n_rx
            for src_pos in tx_flat.unique_positions:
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
                ism_paths_list = [unique_ism_paths[u] for u in tx_flat.ch_to_unique]

        # --- Stage 2 & 3: Ray tracing + per-pair ISM/RT/HPF synthesis ---
        stage3_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        try:
            rt_by_rx_tx: Optional[List[List[np.ndarray]]] = None
            if self._rt is not None:
                rt_by_rx_tx, stage3_pool = self._run_rt_stage(
                    tx_positions=tx_flat.positions,
                    tx_dirs=tx_flat.dirs,
                    tx_to_usrc=tx_flat.ch_to_unique,
                    unique_mic_positions=rx_flat.unique_positions,
                    umic_locs_f32=umic_locs_f32,
                    umics_inside=umics_inside,
                    rx_dirs=rx_flat.dirs,
                    rx_to_umic=rx_flat.ch_to_unique,
                    rng=rng,
                    fdl=self._rir.frac_delay_length,
                    stage3_pool=stage3_pool,
                )
            pair_outputs, stage3_pool = self._synthesize_rir_pairs(
                rx_positions=rx_flat.positions,
                rx_dirs=rx_flat.dirs,
                rx_to_umic=rx_flat.ch_to_unique,
                tx_dirs=tx_flat.dirs,
                tx_to_usrc=tx_flat.ch_to_unique,
                ism_data=ism_data,
                rt_by_rx_tx=rt_by_rx_tx,
                stage3_pool=stage3_pool,
            )
        finally:
            if stage3_pool is not None:
                stage3_pool.shutdown(wait=True)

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
        for rx, tx, rir, ir_ism, ir_rt in pair_outputs:
            rir_grid[rx][tx] = rir
            if ism_grid is not None:
                ism_grid[rx][tx] = ir_ism
            if rt_grid is not None:
                rt_grid[rx][tx] = ir_rt

        rirs, lengths = _pack_rirs(rir_grid)
        ism_rirs = (
            _pack_rirs(ism_grid, min_len=rirs.shape[2])[0]
            if ism_grid is not None
            else None
        )
        rt_rirs = (
            _pack_rirs(rt_grid, min_len=rirs.shape[2])[0]
            if rt_grid is not None
            else None
        )
        has_dir_mics = any(_is_directional_directivity(d) for d in rx_flat.dirs)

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
        hoa_rt_synth_fn = None
        if self._rt is not None and not self._geometry.is_anechoic:

            def _synth_rt_anchors(anchor_times: np.ndarray) -> Tuple[np.ndarray, ...]:
                return self._compute_rt_anchor_rirs(
                    src_tuple, mic_tuple, anchor_times, dur, seed
                )

            def _synth_hoa_rt(
                anchor_times: np.ndarray,
                mic_rot_by_obj: List[np.ndarray],
                hoa_order: int,
            ) -> _DynamicHOARTData:
                return self._compute_hoa_rt_data(
                    src_tuple,
                    mic_tuple,
                    anchor_times,
                    mic_rot_by_obj,
                    dur,
                    hoa_order,
                    seed,
                )

            rt_anchor_synth_fn = _synth_rt_anchors
            hoa_rt_synth_fn = _synth_hoa_rt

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
            hoa_rt_synth_fn=hoa_rt_synth_fn,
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
