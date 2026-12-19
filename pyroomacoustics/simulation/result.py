# Signal-independent RIR simulation results, auralization, and analysis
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
"""Simulation result containers (`RIRResult`, `RenderResult`, `ISMPaths`, `ReflectionPath`) and signal rendering."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import sosfiltfilt

from ..experimental import measure_rt60 as _measure_rt60
from .config import SeedLike
from .noise import Noise, _resolve_rng

if TYPE_CHECKING:
    from .geometry import RoomGeometry


def _polygon_plane(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(origin, unit_normal)`` for a 3D planar polygon ``(K, 3)``."""
    rel = corners - corners[0]
    cross_sum = np.sum(np.cross(rel[:-1], rel[1:]), axis=0)
    norm = float(np.linalg.norm(cross_sum))
    if norm <= 1e-12:
        return corners[0], np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return corners[0], cross_sum / norm


def _check_index(name: str, idx: int, limit: int) -> int:
    if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
        raise TypeError(f"`{name}` must be an integer (got {type(idx).__name__}).")
    val = int(idx)
    if limit <= 0:
        raise IndexError(f"`{name}` index {val} out of range (empty).")
    if not (0 <= val < limit):
        raise IndexError(f"`{name}` must be in [0, {limit - 1}] (got {val}).")
    return val


def _validate_channel_counts(name: str, counts, total: int) -> Tuple[int, ...]:
    if isinstance(counts, (str, bytes, bytearray, memoryview)) or not isinstance(
        counts, Sequence
    ):
        raise TypeError(
            f"`{name}` must be a sequence of positive integers "
            f"(got {type(counts).__name__})."
        )
    out = []
    for idx, c in enumerate(counts):
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)):
            raise TypeError(
                f"`{name}[{idx}]` must be an integer (got {type(c).__name__})."
            )
        out.append(int(c))
    tup = tuple(out)
    if any(c < 1 for c in tup) or sum(tup) != total:
        raise ValueError(
            f"`{name}` must contain positive ints summing to {total} (got {tup})."
        )
    return tup


def _channel_slice(counts: Tuple[int, ...], idx: int, name: str) -> slice:
    """Return the flattened channel slice for logical transducer ``idx``."""
    i = _check_index(name, idx, len(counts))
    start = sum(counts[:i])
    return slice(start, start + counts[i])


def _apply_zero_phase_hpf(buf: np.ndarray, hpf_sos: Optional[np.ndarray]) -> np.ndarray:
    """Apply zero-phase ``sosfiltfilt`` with safe short-buffer ``padlen`` handling."""
    if hpf_sos is None or buf.size <= 1 or not np.any(buf != 0):
        return buf
    default_padlen = 3 * (2 * hpf_sos.shape[0] + 1)
    if buf.size > default_padlen:
        return np.ascontiguousarray(sosfiltfilt(hpf_sos, buf))
    return np.ascontiguousarray(sosfiltfilt(hpf_sos, buf, padlen=buf.size - 1))


def _validate_clean_mix(clean_mix, n_mics: int) -> np.ndarray:
    """Validate and coerce ``clean_mix`` to finite real-valued ``(n_mics, T)`` float64."""
    raw_mix = np.asarray(clean_mix)
    if np.iscomplexobj(raw_mix):
        raise TypeError("`clean_mix` must be a real-valued array (got complex dtype).")
    mix_arr = raw_mix.astype(np.float64, copy=False)
    if mix_arr.ndim != 2 or mix_arr.shape[0] != n_mics:
        raise ValueError(
            f"`clean_mix` must have shape ({n_mics}, n_samples) (got {mix_arr.shape})."
        )
    if not np.all(np.isfinite(mix_arr)):
        raise ValueError("`clean_mix` must contain only finite values.")
    return mix_arr


def _add_noise_impl(
    result_obj,
    clean_mix: np.ndarray,
    noise: Optional["NoiseInput"],
    *,
    seed: SeedLike = None,
    return_noise: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Shared ``add_noise`` implementation for ``RIRResult`` and ``DynamicResult``."""
    mix_arr = _validate_clean_mix(clean_mix, result_obj.n_mics)
    noises = _normalize_noises(noise)
    if not noises:
        if return_noise:
            return mix_arr.copy(), None
        return mix_arr.copy()
    noise_arr = result_obj.generate_noise(mix_arr, noises, seed=seed)
    noisy_mix = mix_arr + noise_arr
    if return_noise:
        return noisy_mix, noise_arr
    return noisy_mix


@dataclass(frozen=True)
class ReflectionPath:
    """
    Reconstructed 3D specular reflection path for a single ``(mic, image)`` pair.

    All sequences and bounce coordinates are ordered in physical sound
    propagation order from the real source to the microphone (first reflection
    to last reflection).

    Attributes
    ----------
    source_position : ndarray, shape (3,)
        Real 3D source coordinates.
    mic_position : ndarray, shape (3,)
        3D microphone coordinates.
    image_index : int
        Index of the image source in :py:class:`ISMPaths`.
    mic_index : int
        Index of the microphone in :py:class:`ISMPaths`.
    order : int
        Total number of wall reflections (``len(wall_indices)``).
    wall_indices : ndarray, shape (order,), dtype int32
        Ordered indices of the walls hit from source to microphone (empty for
        the order-0 direct path).
    wall_names : tuple of str
        Ordered names of the walls hit (e.g., ``("west", "ceiling")``).
    bounce_points : ndarray, shape (order, 3), dtype float64
        3D specular reflection points on each wall in source-to-microphone
        order (shape ``(0, 3)`` for the direct path).
    points : ndarray, shape (order + 2, 3), dtype float64
        Complete 3D polyline ``[source_position, *bounce_points, mic_position]``.
    path_length : float
        Total Euclidean propagation distance in meters.
    """

    source_position: np.ndarray
    mic_position: np.ndarray
    image_index: int
    mic_index: int
    order: int
    wall_indices: np.ndarray
    wall_names: Tuple[str, ...]
    bounce_points: np.ndarray
    points: np.ndarray
    path_length: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReflectionPath):
            return NotImplemented
        return (
            self.image_index == other.image_index
            and self.mic_index == other.mic_index
            and self.order == other.order
            and self.wall_names == other.wall_names
            and self.path_length == other.path_length
            and np.array_equal(self.source_position, other.source_position)
            and np.array_equal(self.mic_position, other.mic_position)
            and np.array_equal(self.wall_indices, other.wall_indices)
            and np.array_equal(self.bounce_points, other.bounce_points)
            and np.array_equal(self.points, other.points)
        )


def _make_readonly(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


@dataclass
class ISMPaths:
    """
    Image source method (ISM) geometric paths for a single source.

    All coordinate arrays use the canonical row-major ``(..., 3)`` layout.

    Use :py:meth:`reconstruct_path`, :py:meth:`reconstruct_paths`, or
    :py:meth:`wall_sequence` to compute ordered wall sequences and 3D bounce
    points on demand for any visible ``(mic, image)`` pair.

    Attributes
    ----------
    images : ndarray, shape (n_images, 3)
        3D positions of visible image sources (including order-0 direct path).
    orders : ndarray, shape (n_images,)
        Total reflection order of each image source.
    orders_xyz : ndarray, shape (n_images, 3)
        Per-axis reflection order (populated for shoebox rooms; zeros otherwise).
    gen_walls : ndarray, shape (n_images,)
        Generating wall index (``-1`` for direct path or shoebox rooms).
    attenuations : ndarray, shape (n_bands, n_images)
        Cumulative wall transmission attenuation per frequency band.
    visible_mics : ndarray, shape (n_mics, n_images)
        Boolean visibility mask for each microphone and image source.
    source_directions : ndarray, shape (n_mics, n_images, 3)
        Unit departure vectors from the real source toward each microphone path.
    source_position : ndarray or None, shape (3,)
        Real 3D source coordinates (populated by :py:class:`Simulator`).
    mic_positions : ndarray or None, shape (n_mics, 3)
        3D microphone coordinates (populated by :py:class:`Simulator`).
    """

    images: np.ndarray
    orders: np.ndarray
    orders_xyz: np.ndarray
    gen_walls: np.ndarray
    attenuations: np.ndarray
    visible_mics: np.ndarray
    source_directions: np.ndarray
    source_position: Optional[np.ndarray] = None
    mic_positions: Optional[np.ndarray] = None
    _geometry: Optional["RoomGeometry"] = field(default=None, repr=False, compare=False)
    _wall_seq_data: Optional[np.ndarray] = field(default=None, repr=False)
    _wall_seq_offsets: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_images(self) -> int:
        """Number of visible image sources (including order-0 direct path)."""
        return int(self.images.shape[0])

    @property
    def n_mics(self) -> int:
        """Number of microphones tracked in ``visible_mics``."""
        return int(self.visible_mics.shape[0])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ISMPaths):
            return NotImplemented
        return (
            np.array_equal(self.images, other.images)
            and np.array_equal(self.orders, other.orders)
            and np.array_equal(self.orders_xyz, other.orders_xyz)
            and np.array_equal(self.gen_walls, other.gen_walls)
            and np.array_equal(self.attenuations, other.attenuations)
            and np.array_equal(self.visible_mics, other.visible_mics)
            and np.array_equal(self.source_directions, other.source_directions)
            and _opt_array_equal(self.source_position, other.source_position)
            and _opt_array_equal(self.mic_positions, other.mic_positions)
            and _opt_array_equal(self._wall_seq_data, other._wall_seq_data)
            and _opt_array_equal(self._wall_seq_offsets, other._wall_seq_offsets)
        )

    def _require_context(self) -> Tuple["RoomGeometry", np.ndarray, np.ndarray]:
        if (
            self._geometry is None
            or self.source_position is None
            or self.mic_positions is None
        ):
            raise RuntimeError(
                "Path reconstruction requires geometry, source_position, and "
                "mic_positions context (obtain ISMPaths from "
                "Simulator.compute_rir(..., return_paths=True))."
            )
        return self._geometry, self.source_position, self.mic_positions

    def _shoebox_path_arrays(
        self,
        src_pos: np.ndarray,
        mic_pos: np.ndarray,
        order_xyz: np.ndarray,
        dims: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Analytical slab back-tracing for an axis-aligned shoebox room.

        Returns ``(wall_indices, bounce_points)`` ordered from source to mic.
        """
        img_pos = np.empty(3, dtype=np.float64)
        for d in range(3):
            p = int(order_xyz[d])
            L = float(dims[d])
            s = float(src_pos[d])
            img_pos[d] = p * L + ((L - s) if (abs(p) & 1) else s)

        crossings: List[Tuple[float, int, int, int]] = []
        for d in range(3):
            p = int(order_xyz[d])
            if p == 0:
                continue
            L = float(dims[d])
            m_d = float(mic_pos[d])
            delta_d = float(img_pos[d]) - m_d
            k_iter = range(1, p + 1) if p > 0 else range(0, p, -1)
            for k in k_iter:
                plane_coord = k * L
                if abs(delta_d) < 1e-15:
                    t = 0.0
                else:
                    t = (plane_coord - m_d) / delta_d
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                wall_idx = 2 * d + (1 if (k & 1) else 0)
                crossings.append((t, d, k, wall_idx))

        # Sort by t descending (1 -> 0 = source to microphone propagation order);
        # deterministic tie-break on (axis, wall_idx) for exact edge/corner hits.
        crossings.sort(key=lambda item: (-item[0], item[1], item[3]))

        k_total = len(crossings)
        wall_indices = np.empty(k_total, dtype=np.int32)
        bounce_points = np.empty((k_total, 3), dtype=np.float64)

        for idx, (t, cross_axis, k, wall_idx) in enumerate(crossings):
            wall_indices[idx] = wall_idx
            for a in range(3):
                L_a = float(dims[a])
                if a == cross_axis:
                    bounce_points[idx, a] = L_a if (k & 1) else 0.0
                else:
                    q = float(mic_pos[a]) + t * (float(img_pos[a]) - float(mic_pos[a]))
                    cell = math.floor(q / L_a)
                    rem = q - cell * L_a
                    folded = (L_a - rem) if (cell & 1) else rem
                    if folded < 0.0:
                        folded = 0.0
                    elif folded > L_a:
                        folded = L_a
                    bounce_points[idx, a] = folded

        return wall_indices, bounce_points

    def _general_wall_indices(self, image: int) -> np.ndarray:
        if self._wall_seq_data is None or self._wall_seq_offsets is None:
            raise RuntimeError(
                "Wall-sequence data is unavailable on this ISMPaths instance."
            )
        off0 = int(self._wall_seq_offsets[image])
        off1 = int(self._wall_seq_offsets[image + 1])
        return np.asarray(self._wall_seq_data[off0:off1], dtype=np.int32)

    def _general_path_arrays(
        self,
        geometry: "RoomGeometry",
        src_pos: np.ndarray,
        mic_pos: np.ndarray,
        image: int,
        plane_cache: Optional[dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward-reflect ``src_pos`` through the recorded wall sequence and
        back-trace exact bounce intersections from ``mic_pos``.
        """
        wall_indices = self._general_wall_indices(image).copy()
        k_total = wall_indices.shape[0]
        if k_total == 0:
            return wall_indices, np.zeros((0, 3), dtype=np.float64)

        planes: List[Tuple[np.ndarray, np.ndarray]] = []
        img_chain: List[np.ndarray] = []
        s_cur = src_pos
        for w_idx in wall_indices.tolist():
            if plane_cache is not None and w_idx in plane_cache:
                o_w, n_w = plane_cache[w_idx]
            else:
                o_w, n_w = _polygon_plane(geometry.wall_corners[w_idx])
                if plane_cache is not None:
                    plane_cache[w_idx] = (o_w, n_w)
            planes.append((o_w, n_w))
            s_cur = s_cur - 2.0 * float(np.dot(s_cur - o_w, n_w)) * n_w
            img_chain.append(s_cur)

        bounce_points = np.empty((k_total, 3), dtype=np.float64)
        p_cur = mic_pos
        for r in range(k_total - 1, -1, -1):
            o_w, n_w = planes[r]
            d = img_chain[r] - p_cur
            denom = float(np.dot(d, n_w))
            if abs(denom) > 1e-12:
                t = float(np.dot(o_w - p_cur, n_w)) / denom
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            else:
                t = 0.5
            bounce = p_cur + t * d
            bounce_points[r] = bounce
            p_cur = bounce

        return wall_indices, bounce_points

    def wall_sequence(
        self, image: int, *, mic: Optional[int] = None
    ) -> Tuple[int, ...]:
        """
        Return the ordered wall indices hit by image source ``image``, in sound
        propagation order (from real source to microphone).

        For general 3D rooms, each image source has a unique reflection sequence
        independent of the microphone, so ``mic`` is optional (if provided,
        visibility from ``mic`` is verified).

        For shoebox rooms, multi-axis reflections (e.g., bouncing off both an
        x-wall and a y-wall) have a microphone-dependent wall order, so ``mic``
        is required whenever reflections occur on more than one axis.

        Parameters
        ----------
        image : int
            Image source index in ``[0, n_images - 1]``.
        mic : int, optional
            Keyword-only microphone index in ``[0, n_mics - 1]``. Required for
            multi-axis shoebox reflections.

        Returns
        -------
        tuple of int
            Wall indices in propagation order (empty tuple ``()`` for order 0).
        """
        img_i = _check_index("image", image, self.n_images)
        if mic is not None:
            mic_i = _check_index("mic", mic, self.n_mics)
            if not bool(self.visible_mics[mic_i, img_i]):
                raise ValueError(
                    f"Image source {img_i} is not visible from microphone {mic_i}."
                )
        else:
            mic_i = None

        order = int(self.orders[img_i])
        if order == 0:
            return ()

        # General room: recorded wall sequence is independent of mic.
        if self._wall_seq_data is not None and self._wall_seq_offsets is not None:
            return tuple(int(w) for w in self._general_wall_indices(img_i).tolist())

        # Shoebox room: single-axis reflections have a unique order regardless of mic;
        # multi-axis reflections require a microphone position to resolve wall order.
        if self._geometry is not None and self._geometry.is_shoebox:
            order_xyz = self.orders_xyz[img_i]
            nonzero_axes = [d for d in range(3) if int(order_xyz[d]) != 0]
            if len(nonzero_axes) == 1:
                d = nonzero_axes[0]
                p = int(order_xyz[d])
                k_src_to_mic = range(p, 0, -1) if p > 0 else range(p + 1, 1)
                return tuple(2 * d + (1 if (k & 1) else 0) for k in k_src_to_mic)
            if mic_i is None:
                raise ValueError(
                    "Wall sequence for a multi-axis ShoeBox reflection depends on "
                    "the microphone location; pass `mic=<index>` (e.g. "
                    "`paths.wall_sequence(image, mic=0)`)."
                )
            path = self.reconstruct_path(mic_i, img_i)
            return tuple(int(w) for w in path.wall_indices.tolist())

        if self._geometry is None:
            raise RuntimeError(
                "Wall-sequence reconstruction requires geometry context (obtain "
                "ISMPaths from Simulator.compute_rir(..., return_paths=True))."
            )
        raise RuntimeError(
            "Wall-sequence data is unavailable on this ISMPaths instance."
        )

    def _reconstruct_path_impl(
        self, mic_i: int, img_i: int, plane_cache: Optional[dict] = None
    ) -> ReflectionPath:
        geometry, src_pos, mic_positions = self._require_context()
        src_p = np.asarray(src_pos, dtype=np.float64).copy()
        mic_p = np.asarray(mic_positions[mic_i], dtype=np.float64).copy()
        order = int(self.orders[img_i])

        if order == 0 or geometry.is_anechoic:
            wall_indices = np.zeros(0, dtype=np.int32)
            bounce_points = np.zeros((0, 3), dtype=np.float64)
        elif geometry.is_shoebox:
            wall_indices, bounce_points = self._shoebox_path_arrays(
                src_p, mic_p, self.orders_xyz[img_i], geometry.dims
            )
        else:
            wall_indices, bounce_points = self._general_path_arrays(
                geometry, src_p, mic_p, img_i, plane_cache=plane_cache
            )

        wall_names = tuple(geometry.wall_names[int(w)] for w in wall_indices.tolist())
        if bounce_points.shape[0] > 0:
            points = np.vstack([src_p[None, :], bounce_points, mic_p[None, :]])
        else:
            points = np.vstack([src_p[None, :], mic_p[None, :]])
        path_length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

        return ReflectionPath(
            source_position=_make_readonly(src_p),
            mic_position=_make_readonly(mic_p),
            image_index=img_i,
            mic_index=mic_i,
            order=int(wall_indices.shape[0]),
            wall_indices=_make_readonly(wall_indices),
            wall_names=wall_names,
            bounce_points=_make_readonly(bounce_points),
            points=_make_readonly(points),
            path_length=path_length,
        )

    def reconstruct_path(self, mic: int, image: int) -> ReflectionPath:
        """
        Reconstruct the exact unperturbed 3D specular reflection path (ordered
        walls and 3D bounce points) on demand for a visible ``(mic, image)`` pair.

        Note that when randomized ISM (``ISMConfig(use_rand_ism=True)``) is
        enabled, ``ISMPaths.images`` stores the randomly displaced coordinates
        used for RIR delay synthesis, whereas ``reconstruct_path`` always
        reconstructs the exact unperturbed geometric reflection path from
        ``source_position`` to ``mic_positions[mic]``.

        Parameters
        ----------
        mic : int
            Microphone index in ``[0, n_mics - 1]``.
        image : int
            Image source index in ``[0, n_images - 1]``.

        Returns
        -------
        ReflectionPath
            Immutable path container ordered from real source to microphone.
        """
        mic_i = _check_index("mic", mic, self.n_mics)
        img_i = _check_index("image", image, self.n_images)
        if not bool(self.visible_mics[mic_i, img_i]):
            raise ValueError(
                f"Image source {img_i} is not visible from microphone {mic_i}."
            )
        return self._reconstruct_path_impl(mic_i, img_i)

    def reconstruct_paths(
        self, mic: int, *, max_order: Optional[int] = None
    ) -> List[ReflectionPath]:
        """
        Reconstruct all visible reflection paths for microphone ``mic``,
        optionally filtered to reflection order ``<= max_order``.

        Parameters
        ----------
        mic : int
            Microphone index in ``[0, n_mics - 1]``.
        max_order : int, optional
            Maximum reflection order to include (default: all orders).

        Returns
        -------
        list of ReflectionPath
        """
        mic_i = _check_index("mic", mic, self.n_mics)
        if max_order is not None:
            if isinstance(max_order, bool) or not isinstance(
                max_order, (int, np.integer)
            ):
                raise TypeError("`max_order` must be a non-negative integer or None.")
            max_ord_i = int(max_order)
            if max_ord_i < 0:
                raise ValueError(f"`max_order` must be >= 0 (got {max_ord_i}).")
        else:
            max_ord_i = None

        self._require_context()
        mask = self.visible_mics[mic_i].astype(bool)
        if max_ord_i is not None:
            mask = mask & (self.orders <= max_ord_i)
        plane_cache: dict = {}
        return [
            self._reconstruct_path_impl(mic_i, int(img_i), plane_cache=plane_cache)
            for img_i in np.flatnonzero(mask).tolist()
        ]


def _opt_array_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return np.array_equal(a, b)


NoiseInput = Union[Noise, Sequence[Noise]]


def _normalize_noises(noise: Optional[NoiseInput]) -> Tuple[Noise, ...]:
    if noise is None:
        return ()
    if isinstance(noise, Noise):
        return (noise,)
    if isinstance(noise, Sequence) and not isinstance(noise, (str, bytes)):
        out = tuple(noise)
        for item in out:
            if not isinstance(item, Noise):
                raise TypeError(
                    f"`noise` elements must be Noise instances (got {type(item).__name__})."
                )
        return out
    raise TypeError(
        f"`noise` must be a Noise instance, a sequence of Noise instances, or None "
        f"(got {type(noise).__name__})."
    )


@dataclass(frozen=True)
class RenderResult:
    """
    Detailed output returned by :py:meth:`RIRResult.render` when
    ``return_details=True``.

    Attributes
    ----------
    mix : ndarray, shape (n_mics, n_samples)
        Final microphone signals (``clean_mix + noise`` when noise was added,
        otherwise equal to ``clean_mix``).
    clean_mix : ndarray, shape (n_mics, n_samples)
        Clean microphone signals before background noise addition
        (``premix.sum(axis=0)``).
    premix : ndarray, shape (n_sources, n_mics, n_samples)
        Individual source signals convolved with their respective RIRs prior to
        mixing.
    noise : ndarray or None, shape (n_mics, n_samples)
        Total generated background noise added to ``clean_mix``, or ``None`` if
        no noise was requested.
    """

    mix: np.ndarray
    clean_mix: np.ndarray
    premix: np.ndarray
    noise: Optional[np.ndarray] = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RenderResult):
            return NotImplemented
        return (
            np.array_equal(self.mix, other.mix)
            and np.array_equal(self.clean_mix, other.clean_mix)
            and np.array_equal(self.premix, other.premix)
            and _opt_array_equal(self.noise, other.noise)
        )


@dataclass
class RIRResult:
    """
    Immutable-style container for computed Room Impulse Responses (RIRs).

    RIRs are stored in a dense zero-padded 3D array ``rirs`` of shape
    ``(n_mics, n_sources, n_samples)`` together with exact unpadded lengths
    ``lengths`` of shape ``(n_mics, n_sources)``.

    Attributes
    ----------
    rirs : ndarray, shape (n_mics, n_sources, n_samples)
        Zero-padded room impulse responses.
    lengths : ndarray, shape (n_mics, n_sources)
        Exact unpadded length (in samples) for each ``(mic, source)`` pair.
    fs : int or float
        Sampling frequency in Hz.
    ism_rirs : ndarray or None, shape (n_mics, n_sources, n_samples)
        Optional pre-HPF ISM-only component, zero-padded to ``n_samples``
        (populated when ``return_components=True``).
    rt_rirs : ndarray or None, shape (n_mics, n_sources, n_samples)
        Optional pre-HPF ray-tracing-only component, zero-padded to
        ``n_samples`` (populated when ``return_components=True``).
    ism_paths : list[ISMPaths] or None
        Optional per-source image source geometry (populated when
        ``return_paths=True``).
    mic_positions : ndarray or None, shape (n_mics, 3)
        Optional 3D microphone positions (populated by :py:class:`Simulator` and
        used automatically by spatially coherent noises such as
        :py:class:`DiffuseNoise`).
    speed_of_sound : float or None
        Optional speed of sound in m/s (populated by :py:class:`Simulator`).
    has_directional_mics : bool
        ``True`` if any microphone channel has a non-omnidirectional directivity.
    mic_channel_counts : tuple of int
        Number of channels contributed by each input :py:class:`Microphone`
        transducer (sums to ``n_mics``). Defaults to ``(1,) * n_mics``.
    source_channel_counts : tuple of int
        Number of channels contributed by each input :py:class:`Source`
        transducer (sums to ``n_sources``). Defaults to ``(1,) * n_sources``.
    """

    rirs: np.ndarray
    lengths: np.ndarray
    fs: Union[int, float]
    ism_rirs: Optional[np.ndarray] = None
    rt_rirs: Optional[np.ndarray] = None
    ism_paths: Optional[List[ISMPaths]] = None
    mic_positions: Optional[np.ndarray] = None
    speed_of_sound: Optional[float] = None
    has_directional_mics: bool = False
    mic_channel_counts: Optional[Tuple[int, ...]] = None
    source_channel_counts: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        n_m = int(self.rirs.shape[0])
        n_s = int(self.rirs.shape[1])
        if self.mic_channel_counts is None:
            self.mic_channel_counts = (1,) * n_m
        else:
            self.mic_channel_counts = _validate_channel_counts(
                "mic_channel_counts", self.mic_channel_counts, n_m
            )
        if self.source_channel_counts is None:
            self.source_channel_counts = (1,) * n_s
        else:
            self.source_channel_counts = _validate_channel_counts(
                "source_channel_counts", self.source_channel_counts, n_s
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RIRResult):
            return NotImplemented
        return (
            self.fs == other.fs
            and np.array_equal(self.rirs, other.rirs)
            and np.array_equal(self.lengths, other.lengths)
            and _opt_array_equal(self.ism_rirs, other.ism_rirs)
            and _opt_array_equal(self.rt_rirs, other.rt_rirs)
            and self.ism_paths == other.ism_paths
            and _opt_array_equal(self.mic_positions, other.mic_positions)
            and self.speed_of_sound == other.speed_of_sound
            and self.has_directional_mics == other.has_directional_mics
            and self.mic_channel_counts == other.mic_channel_counts
            and self.source_channel_counts == other.source_channel_counts
        )

    def mic_channel_slice(self, mic_index: int) -> slice:
        """Return the channel slice in ``rirs`` for input microphone ``mic_index``."""
        return _channel_slice(self.mic_channel_counts, mic_index, "mic_index")

    def source_channel_slice(self, source_index: int) -> slice:
        """Return the channel slice in ``rirs`` for input source ``source_index``."""
        return _channel_slice(self.source_channel_counts, source_index, "source_index")

    def mic_rirs(self, mic_index: int) -> np.ndarray:
        """Return RIRs for input microphone ``mic_index``, shape ``(n_ch, n_sources, n_samples)``."""
        return self.rirs[self.mic_channel_slice(mic_index), :, :]

    def source_rirs(self, source_index: int) -> np.ndarray:
        """Return RIRs for input source ``source_index``, shape ``(n_mics, n_ch, n_samples)``."""
        return self.rirs[:, self.source_channel_slice(source_index), :]

    @property
    def n_mics(self) -> int:
        """Total number of flattened microphone channels (``sum(mic_channel_counts)``)."""
        return int(self.rirs.shape[0])

    @property
    def n_sources(self) -> int:
        """Total number of flattened source channels (``sum(source_channel_counts)``)."""
        return int(self.rirs.shape[1])

    @property
    def n_samples(self) -> int:
        """Padded RIR length in samples."""
        return int(self.rirs.shape[2])

    def to_jagged(self) -> List[List[np.ndarray]]:
        """
        Return the exact unpadded RIRs as ``list[list[ndarray]]`` indexed
        ``[mic][source]``, matching legacy ``Room.rir``.
        """
        return [
            [
                self.rirs[m, s, : int(self.lengths[m, s])].copy()
                for s in range(self.n_sources)
            ]
            for m in range(self.n_mics)
        ]

    def _normalize_signals(self, signals) -> List[Optional[np.ndarray]]:
        n_src = self.n_sources
        if isinstance(signals, np.ndarray):
            if signals.ndim == 1:
                if n_src != 1:
                    raise ValueError(
                        f"Expected {n_src} source signals, got a single 1D array."
                    )
                return [signals]
            if signals.ndim == 2:
                if signals.shape[0] != n_src:
                    raise ValueError(
                        f"Expected signals of shape ({n_src}, T), got {signals.shape}."
                    )
                return [signals[s] for s in range(n_src)]
            raise ValueError(
                f"`signals` ndarray must be 1D or 2D (got ndim={signals.ndim})."
            )

        if isinstance(signals, Sequence) and not isinstance(signals, (str, bytes)):
            # Distinguish a single 1D numeric list for n_src == 1 vs sequence of signals.
            if n_src == 1 and len(signals) > 0 and np.isscalar(signals[0]):
                return [np.asarray(signals)]
            if len(signals) != n_src:
                raise ValueError(
                    f"Expected {n_src} source signals (got {len(signals)})."
                )
            out = []
            for s, sig in enumerate(signals):
                if sig is None:
                    out.append(None)
                else:
                    arr = np.asarray(sig)
                    if arr.ndim != 1:
                        raise ValueError(
                            f"Signal {s} must be 1D (got shape {arr.shape})."
                        )
                    out.append(arr)
            return out

        raise TypeError(
            "`signals` must be a 1D/2D numpy array or a sequence of 1D arrays."
        )

    def convolve(
        self,
        signals,
        *,
        delays: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """
        Propagate dry source signals through the computed RIRs without mixing
        or adding noise.

        Parameters
        ----------
        signals : ndarray or sequence of ndarray
            Source waveforms: a 1D array ``(T,)`` when ``n_sources == 1``, a
            2D array ``(n_sources, T)``, or a sequence of ``n_sources`` 1D
            arrays (which may have different lengths or ``None`` for silent
            sources).
        delays : sequence of float, optional
            Per-source onset delays in seconds (non-negative). Defaults to zeros.

        Returns
        -------
        premix : ndarray, shape (n_sources, n_mics, n_samples), dtype float64
            Reverberant microphone images for each individual source.
        """
        sig_list = self._normalize_signals(signals)
        M = self.n_mics
        S = self.n_sources

        if delays is None:
            delay_arr = np.zeros(S, dtype=np.float64)
        else:
            delay_arr = np.asarray(delays, dtype=np.float64)
            if delay_arr.shape != (S,):
                raise ValueError(
                    f"`delays` must have length {S} (got shape {delay_arr.shape})."
                )
        if not np.all(np.isfinite(delay_arr)) or np.any(delay_arr < 0.0):
            raise ValueError(
                f"`delays` must contain finite non-negative values (got {delay_arr})."
            )

        max_len_rir = int(self.lengths.max()) if self.lengths.size > 0 else 0
        max_sig_len = 0
        for s in range(S):
            if sig_list[s] is not None and sig_list[s].shape[0] > 0:
                end_s = sig_list[s].shape[0] + int(np.floor(delay_arr[s] * self.fs))
                if end_s > max_sig_len:
                    max_sig_len = end_s

        L = max(0, max_len_rir + max_sig_len - 1)
        if L % 2 == 1:
            L += 1

        premix = np.zeros((S, M, L), dtype=np.float64)

        for s in range(S):
            sig_arr = sig_list[s]
            if sig_arr is None or sig_arr.shape[0] == 0:
                continue
            sig_len = sig_arr.shape[0]
            d = int(np.floor(delay_arr[s] * self.fs))
            h_lens = self.lengths[:, s]
            max_h_len = int(h_lens.max())
            if max_h_len == 0:
                continue

            conv_len = sig_len + max_h_len - 1
            fshape = sp_fft.next_fast_len(conv_len, real=True)
            conv_dtype = np.result_type(sig_arr.dtype, self.rirs.dtype, np.float32)
            sig_f = sp_fft.rfft(np.asarray(sig_arr, dtype=conv_dtype), n=fshape)

            bytes_per_mic = fshape * np.dtype(conv_dtype).itemsize * 2
            chunk_m = max(1, (64 * 1024 * 1024) // max(1, bytes_per_mic))
            for m0 in range(0, M, chunk_m):
                m1 = min(m0 + chunk_m, M)
                h_mat = np.zeros((m1 - m0, max_h_len), dtype=conv_dtype)
                for j, m in enumerate(range(m0, m1)):
                    hl = int(h_lens[m])
                    h_mat[j, :hl] = self.rirs[m, s, :hl]

                h_f = sp_fft.rfft(h_mat, n=fshape, axis=-1)
                h_f *= sig_f
                conv = sp_fft.irfft(h_f, n=fshape, axis=-1, overwrite_x=True)

                for j, m in enumerate(range(m0, m1)):
                    hl = int(h_lens[m])
                    if hl == 0:
                        continue
                    out_len = sig_len + hl - 1
                    premix[s, m, d : d + out_len] += conv[j, :out_len]

        return premix

    def generate_noise(
        self,
        clean_mix: np.ndarray,
        noise: NoiseInput,
        *,
        seed: SeedLike = None,
    ) -> np.ndarray:
        """
        Generate background noise matching ``clean_mix`` using this result's
        acoustic context (``mic_positions``, ``fs``, ``speed_of_sound``, and
        ``has_directional_mics``).

        When a sequence of :py:class:`Noise` objects is provided, each noise is
        generated independently (drawing sequentially from the same seeded RNG)
        with its ``snr`` measured independently relative to ``clean_mix``, and
        all components are summed together (e.g., two uncorrelated +10 dB
        noises sum to ~+7 dB combined SNR).

        Parameters
        ----------
        clean_mix : ndarray, shape (n_mics, n_samples)
            Clean mixed microphone signals (used for output shape and SNR scaling).
        noise : Noise or sequence of Noise
            One or more stateless :py:class:`Noise` generators.
        seed : int, SeedSequence, Generator, or None, optional
            Explicit seed or ``np.random.Generator``.

        Returns
        -------
        ndarray, shape (n_mics, n_samples), dtype float64
            Total generated background noise.
        """
        if noise is None:
            raise TypeError(
                "`noise` must be a Noise instance or sequence of Noise instances (got None)."
            )
        mix_arr = _validate_clean_mix(clean_mix, self.n_mics)
        noises = _normalize_noises(noise)
        total = np.zeros(mix_arr.shape, dtype=np.float64)
        if not noises:
            return total

        rng = _resolve_rng(seed)
        for noz in noises:
            total += noz.generate(mix_arr, rir_result=self, seed=rng)
        return total

    def add_noise(
        self,
        clean_mix: np.ndarray,
        noise: Optional[NoiseInput],
        *,
        seed: SeedLike = None,
        return_noise: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        Add background noise to a clean microphone mix (e.g., after custom
        mixing of :py:meth:`convolve` output).

        Parameters
        ----------
        clean_mix : ndarray, shape (n_mics, n_samples)
            Clean mixed microphone signals.
        noise : Noise, sequence of Noise, or None
            Noise generator(s) to apply. If ``None`` or empty, returns a copy
            of ``clean_mix`` unmodified.
        seed : int, SeedSequence, Generator, or None, optional
            Explicit seed or ``np.random.Generator``.
        return_noise : bool, optional
            If ``True``, return ``(noisy_mix, noise_array)`` (with
            ``noise_array=None`` when no noise was applied).

        Returns
        -------
        noisy_mix : ndarray, shape (n_mics, n_samples)
            Noisy microphone signals (or ``(noisy_mix, noise_array)`` when
            ``return_noise=True``).
        """
        return _add_noise_impl(
            self, clean_mix, noise, seed=seed, return_noise=return_noise
        )

    def render(
        self,
        signals,
        *,
        delays: Optional[Sequence[float]] = None,
        noise: Optional[NoiseInput] = None,
        seed: SeedLike = None,
        return_details: bool = False,
    ) -> Union[np.ndarray, RenderResult]:
        """
        Propagate dry source signals through the computed RIRs, sum across
        sources, and optionally add background noise.

        For custom source mixing (e.g., per-source SIR scaling or loudness
        normalization), use :py:meth:`convolve` followed by your own mixing
        logic and :py:meth:`add_noise` (or :py:meth:`generate_noise`).

        This method is completely stateless and uses a local RNG seeded by
        ``seed`` (never global ``pyroomacoustics.random``).

        Parameters
        ----------
        signals : ndarray or sequence of ndarray
            Source waveforms: a 1D array ``(T,)`` when ``n_sources == 1``, a
            2D array ``(n_sources, T)``, or a sequence of ``n_sources`` 1D
            arrays (which may have different lengths or ``None`` for silent
            sources).
        delays : sequence of float, optional
            Per-source onset delays in seconds. Defaults to zeros.
        noise : Noise or sequence of Noise, optional
            One or more stateless :py:class:`Noise` generators (e.g.,
            :py:class:`WhiteNoise`, :py:class:`ColoredNoise`,
            :py:class:`DiffuseNoise`) added to the clean sum. When multiple
            noises are given, each noise's ``snr`` is scaled independently
            relative to ``clean_mix`` and the generated noises are summed.
        seed : int, SeedSequence, Generator, or None, optional
            RNG seed or generator for background noise.
        return_details : bool, optional
            If ``True``, return a :py:class:`RenderResult` containing ``mix``,
            ``clean_mix``, ``premix``, and ``noise``. Default: ``False``.

        Returns
        -------
        ndarray or RenderResult
            Microphone signals of shape ``(n_mics, n_samples)`` when
            ``return_details=False``, or a :py:class:`RenderResult` when
            ``return_details=True``.
        """
        noises = _normalize_noises(noise)
        premix = self.convolve(signals, delays=delays)
        clean_mix = np.sum(premix, axis=0)

        if noises:
            noise_arr: Optional[np.ndarray] = self.generate_noise(
                clean_mix, noises, seed=seed
            )
            mix = clean_mix + noise_arr
        else:
            noise_arr = None
            mix = clean_mix.copy() if return_details else clean_mix

        if return_details:
            return RenderResult(
                mix=mix,
                clean_mix=clean_mix,
                premix=premix,
                noise=noise_arr,
            )
        return mix

    def measure_rt60(
        self,
        decay_db: float = 60.0,
        plot: bool = False,
        label: Optional[str] = None,
        linear_domain_fit: bool = False,
    ) -> np.ndarray:
        """
        Measure the reverberation time (RT60) for every ``(mic, source)`` pair.

        Returns
        -------
        rt60 : ndarray, shape (n_mics, n_sources)
        """
        rt60 = np.zeros((self.n_mics, self.n_sources), dtype=np.float64)
        for m in range(self.n_mics):
            for s in range(self.n_sources):
                lbl = f"{label}-{m}-{s}" if label else ""
                h = self.rirs[m, s, : int(self.lengths[m, s])]
                rt60[m, s] = _measure_rt60(
                    h,
                    fs=self.fs,
                    plot=plot,
                    decay_db=decay_db,
                    label=lbl,
                    linear_domain_fit=linear_domain_fit,
                )
        return rt60

    def plot(
        self,
        select=None,
        FD: bool = False,
        kind: Optional[str] = None,
        seed: SeedLike = None,
    ):
        """Plot RIRs, transfer functions, or spectrograms via :py:func:`plot_rir`."""
        from .plotting import plot_rir

        return plot_rir(self, select=select, FD=FD, kind=kind, seed=seed)
