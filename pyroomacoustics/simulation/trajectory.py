# Immutable 3D position and orientation trajectories for dynamic simulation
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
"""Immutable 3D ``Trajectory`` for moving sources, receivers, and rigid arrays."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from ..directivities import Rotation3D

OrientationInput = Union[
    None,
    Rotation,
    Rotation3D,
    Sequence[Rotation3D],
    np.ndarray,
]


def _check_real_scalar(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"`{name}` must be a real number (got bool).")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"`{name}` must be finite (got {value}).")
    return val


def _rotation_from_tangent(
    tangent: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])
) -> Rotation:
    """Build a right-handed Rotation whose +x axis aligns with ``tangent``."""
    t = np.asarray(tangent, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)
    single = t.ndim == 1
    if single:
        t = t[None, :]

    norms = np.linalg.norm(t, axis=-1, keepdims=True)
    x_axis = np.where(
        norms > 1e-12, t / np.maximum(norms, 1e-12), np.array([[1.0, 0.0, 0.0]])
    )

    # Choose fallback up vector when tangent is nearly parallel to `up`.
    dots = np.abs(x_axis @ up_v)
    alt_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ref_up = np.where((dots > 0.999)[:, None], alt_up[None, :], up_v[None, :])

    y_axis = np.cross(ref_up, x_axis)
    y_norm = np.linalg.norm(y_axis, axis=-1, keepdims=True)
    y_axis = y_axis / np.maximum(y_norm, 1e-12)
    z_axis = np.cross(x_axis, y_axis)

    mats = np.stack(
        [x_axis, y_axis, z_axis], axis=-1
    )  # columns are body axes in world frame
    if single:
        return Rotation.from_matrix(mats[0])
    return Rotation.from_matrix(mats)


def _normalize_orientations(
    orientations: OrientationInput, n_keyframes: int
) -> Optional[Rotation]:
    """Validate and normalize keyframe orientations into a length-K SciPy Rotation."""
    if orientations is None:
        return None

    if isinstance(orientations, Rotation):
        if orientations.single:
            mats = np.broadcast_to(
                orientations.as_matrix()[None, :, :], (n_keyframes, 3, 3)
            ).copy()
            return Rotation.from_matrix(mats)
        if len(orientations) != n_keyframes:
            raise ValueError(
                f"Trajectory.orientations length ({len(orientations)}) must match "
                f"len(times) ({n_keyframes})."
            )
        return Rotation.from_quat(orientations.as_quat().copy())

    if isinstance(orientations, Rotation3D):
        m = np.asarray(orientations._rot_matrix, dtype=np.float64)
        mats = np.broadcast_to(m[None, :, :], (n_keyframes, 3, 3)).copy()
        return Rotation.from_matrix(mats)

    if (
        isinstance(orientations, Sequence)
        and not isinstance(orientations, (str, bytes, bytearray))
        and len(orientations) > 0
        and all(isinstance(o, Rotation3D) for o in orientations)
    ):
        if len(orientations) != n_keyframes:
            raise ValueError(
                f"Trajectory.orientations length ({len(orientations)}) must match "
                f"len(times) ({n_keyframes})."
            )
        mats = np.stack(
            [np.asarray(o._rot_matrix, dtype=np.float64) for o in orientations], axis=0
        )
        return Rotation.from_matrix(mats)

    arr = np.asarray(orientations, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Trajectory.orientations must contain only finite values.")

    if arr.shape == (3, 3):
        arr = np.broadcast_to(arr[None, :, :], (n_keyframes, 3, 3)).copy()
    if arr.shape == (n_keyframes, 3, 3):
        # Verify orthogonality & right-handedness (det ~= +1).
        eye = np.eye(3, dtype=np.float64)[None, :, :]
        orth_err = np.max(np.abs(np.matmul(arr, np.swapaxes(arr, -1, -2)) - eye))
        dets = np.linalg.det(arr)
        if orth_err > 1e-3 or np.any(dets < 0.99):
            raise ValueError(
                "Trajectory.orientations rotation matrices must be proper orthogonal "
                "(R @ R.T == I, det(R) == +1)."
            )
        return Rotation.from_matrix(arr)
    if arr.shape == (4,):
        if np.linalg.norm(arr) <= 1e-12:
            raise ValueError(
                "Trajectory.orientations quaternion cannot have zero norm."
            )
        quats = np.broadcast_to(arr[None, :], (n_keyframes, 4)).copy()
        return Rotation.from_quat(quats)
    if arr.shape == (n_keyframes, 4):
        if np.any(np.linalg.norm(arr, axis=-1) <= 1e-12):
            raise ValueError(
                "Trajectory.orientations quaternions cannot have zero norm."
            )
        return Rotation.from_quat(arr)

    raise ValueError(
        "Trajectory.orientations must be None, a scipy Rotation, a Rotation3D or "
        f"sequence of {n_keyframes} Rotation3D objects, or an array of shape "
        f"({n_keyframes}, 3, 3) / ({n_keyframes}, 4) (got shape {arr.shape})."
    )


@dataclass(frozen=True)
class Trajectory:
    """
    Immutable keyframe-based 3D position and orientation trajectory.

    Positions are interpolated using piecewise-linear or cubic-spline
    interpolation; orientations are interpolated using spherical linear
    interpolation (quaternion SLERP).

    Parameters
    ----------
    times : array_like, shape (K,)
        Strictly increasing keyframe timestamps in seconds (``K >= 1``).
    positions : array_like, shape (K, 3)
        3D Cartesian coordinates ``[x, y, z]`` in meters at each keyframe.
    orientations : Rotation, Rotation3D, sequence of Rotation3D, ndarray, or None, optional
        Body-to-world rotation at each keyframe. Accepts a
        :py:class:`scipy.spatial.transform.Rotation` (single or length ``K``),
        a :py:class:`~pyroomacoustics.directivities.Rotation3D` (single or
        sequence of length ``K``), rotation matrices of shape ``(K, 3, 3)`` or
        ``(3, 3)``, or quaternions ``(x, y, z, w)`` of shape ``(K, 4)`` or
        ``(4,)``. ``None`` (default) uses identity orientation.
    interpolation : {"linear", "cubic"}, optional
        Position interpolation scheme (default: ``"linear"``). ``"cubic"`` uses
        not-a-knot :py:class:`scipy.interpolate.CubicSpline` when ``K >= 2``
        (falling back to constant for ``K == 1``).
    outside : {"clamp", "raise"}, optional
        Behavior when querying times outside ``[times[0], times[-1]]``.
        ``"clamp"`` (default) holds the start/end pose constant; ``"raise"``
        raises ``ValueError``.
    """

    times: np.ndarray
    positions: np.ndarray
    orientations: Optional[Rotation] = None
    interpolation: str = "linear"
    outside: str = "clamp"

    _pos_spline: Optional[CubicSpline] = field(
        default=None, init=False, repr=False, compare=False
    )
    _slerp: Optional[Slerp] = field(default=None, init=False, repr=False, compare=False)
    _quat_array: Optional[np.ndarray] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        t = np.asarray(self.times, dtype=np.float64)
        if t.ndim != 1 or t.shape[0] < 1:
            raise ValueError(
                f"Trajectory.times must be a non-empty 1D array (got shape {t.shape})."
            )
        if not np.all(np.isfinite(t)):
            raise ValueError("Trajectory.times must contain only finite values.")
        if t.shape[0] > 1 and np.any(np.diff(t) <= 0.0):
            raise ValueError("Trajectory.times must be strictly increasing.")

        p = np.asarray(self.positions, dtype=np.float64)
        if p.ndim == 1 and t.shape[0] == 1 and p.shape == (3,):
            p = p[None, :]
        if p.ndim != 2 or p.shape != (t.shape[0], 3):
            raise ValueError(
                f"Trajectory.positions must have shape ({t.shape[0]}, 3) "
                f"(got shape {p.shape})."
            )
        if not np.all(np.isfinite(p)):
            raise ValueError("Trajectory.positions must contain only finite values.")

        if self.interpolation not in ("linear", "cubic"):
            raise ValueError(
                "Trajectory.interpolation must be 'linear' or 'cubic' "
                f"(got {self.interpolation!r})."
            )
        if self.outside not in ("clamp", "raise"):
            raise ValueError(
                f"Trajectory.outside must be 'clamp' or 'raise' (got {self.outside!r})."
            )

        rot = _normalize_orientations(self.orientations, t.shape[0])

        t_ro = np.array(t, dtype=np.float64, order="C", copy=True)
        t_ro.setflags(write=False)
        p_ro = np.array(p, dtype=np.float64, order="C", copy=True)
        p_ro.setflags(write=False)

        object.__setattr__(self, "times", t_ro)
        object.__setattr__(self, "positions", p_ro)
        object.__setattr__(self, "orientations", rot)

        self._init_interpolators()

    def _init_interpolators(self):
        t = self.times
        p = self.positions
        rot = self.orientations

        if self.interpolation == "cubic" and t.shape[0] >= 2:
            spline = CubicSpline(t, p, axis=0, bc_type="not-a-knot")
            object.__setattr__(self, "_pos_spline", spline)
        else:
            object.__setattr__(self, "_pos_spline", None)

        if rot is not None:
            q = np.ascontiguousarray(rot.as_quat(), dtype=np.float64)
            # Canonicalize quaternion sign by the largest-magnitude component
            # (with deterministic first-index tie-break) so sign flips cannot
            # occur near zero components.
            max_idx = np.argmax(np.abs(q), axis=-1)
            lead = q[np.arange(q.shape[0]), max_idx]
            flip = lead < 0.0
            if np.any(flip):
                q[flip] = -q[flip]
            # Eliminate -0.0 so exact equality and hashing stay consistent.
            q[q == 0.0] = 0.0
            q.setflags(write=False)
            object.__setattr__(self, "_quat_array", q)
            if t.shape[0] >= 2:
                object.__setattr__(self, "_slerp", Slerp(t, rot))
            else:
                object.__setattr__(self, "_slerp", None)
        else:
            object.__setattr__(self, "_quat_array", None)
            object.__setattr__(self, "_slerp", None)

    def __getstate__(self):
        return {
            "times": np.array(self.times, copy=True),
            "positions": np.array(self.positions, copy=True),
            "orientations_quat": (
                None
                if self._quat_array is None
                else np.array(self._quat_array, copy=True)
            ),
            "interpolation": self.interpolation,
            "outside": self.outside,
        }

    def __setstate__(self, state):
        t = np.ascontiguousarray(state["times"], dtype=np.float64)
        t.setflags(write=False)
        p = np.ascontiguousarray(state["positions"], dtype=np.float64)
        p.setflags(write=False)
        q = state["orientations_quat"]
        rot = None if q is None else Rotation.from_quat(q)
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "positions", p)
        object.__setattr__(self, "orientations", rot)
        object.__setattr__(self, "interpolation", state["interpolation"])
        object.__setattr__(self, "outside", state["outside"])
        self._init_interpolators()
        if q is not None:
            # Preserve exact serialized canonical quaternions (avoid 1-ULP drift
            # from Rotation.from_quat re-normalization on round-trip).
            q_ro = np.ascontiguousarray(q, dtype=np.float64)
            q_ro.setflags(write=False)
            object.__setattr__(self, "_quat_array", q_ro)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Trajectory):
            return NotImplemented
        if (
            self.interpolation != other.interpolation
            or self.outside != other.outside
            or not np.array_equal(self.times, other.times)
            or not np.array_equal(self.positions, other.positions)
        ):
            return False
        if (self._quat_array is None) != (other._quat_array is None):
            return False
        if self._quat_array is not None:
            return bool(np.array_equal(self._quat_array, other._quat_array))
        return True

    def __hash__(self) -> int:
        q_key = (
            None
            if self._quat_array is None
            else tuple(self._quat_array.ravel().tolist())
        )
        return hash(
            (
                self.interpolation,
                self.outside,
                tuple(self.times.tolist()),
                tuple(self.positions.ravel().tolist()),
                q_key,
            )
        )

    @property
    def n_keyframes(self) -> int:
        """Number of keyframes."""
        return int(self.times.shape[0])

    @property
    def t_start(self) -> float:
        """Start timestamp in seconds."""
        return float(self.times[0])

    @property
    def t_end(self) -> float:
        """End timestamp in seconds."""
        return float(self.times[-1])

    @property
    def duration(self) -> float:
        """Span ``t_end - t_start`` in seconds."""
        return float(self.times[-1] - self.times[0])

    @property
    def has_orientation(self) -> bool:
        """Whether explicit keyframe orientations are defined."""
        return self.orientations is not None

    @property
    def is_static(self) -> bool:
        """True if all keyframes share the exact same position and orientation."""
        if self.n_keyframes <= 1:
            return True
        pos_const = bool(np.all(self.positions == self.positions[0]))
        if not pos_const:
            return False
        if self._quat_array is None:
            return True
        dots = np.abs(self._quat_array @ self._quat_array[0])
        return bool(np.all(dots >= 1.0 - 1e-12))

    def _prepare_query_times(self, t) -> Tuple[np.ndarray, Tuple[int, ...], bool]:
        arr = np.asarray(t, dtype=np.float64)
        scalar = arr.ndim == 0
        if not np.all(np.isfinite(arr)):
            raise ValueError("Query times must contain only finite values.")
        flat = arr.reshape(-1)
        if self.outside == "raise" and flat.size > 0:
            if np.any(flat < self.t_start) or np.any(flat > self.t_end):
                raise ValueError(
                    f"Query times lie outside trajectory range "
                    f"[{self.t_start}, {self.t_end}]."
                )
        clamped = np.clip(flat, self.t_start, self.t_end)
        return clamped, arr.shape, scalar

    def position_at(self, t) -> np.ndarray:
        """
        Evaluate 3D position at time(s) ``t``.

        Parameters
        ----------
        t : float or array_like
            Timestamp(s) in seconds.

        Returns
        -------
        ndarray, shape ``(*np.shape(t), 3)``, dtype float64
        """
        tq, shape, scalar = self._prepare_query_times(t)
        if tq.size == 0:
            return np.empty(shape + (3,), dtype=np.float64)
        if self.n_keyframes == 1:
            out = np.broadcast_to(self.positions[0], (tq.size, 3)).copy()
        elif self._pos_spline is not None:
            out = np.asarray(self._pos_spline(tq), dtype=np.float64)
        else:
            out = np.column_stack(
                [np.interp(tq, self.times, self.positions[:, d]) for d in range(3)]
            )
        if scalar:
            return out[0]
        return out.reshape(shape + (3,))

    def velocity_at(self, t) -> np.ndarray:
        """
        Evaluate 3D velocity vector (m/s) at time(s) ``t``.

        Returns zeros outside ``[t_start, t_end]`` when ``outside="clamp"``.
        """
        arr = np.asarray(t, dtype=np.float64)
        tq, shape, scalar = self._prepare_query_times(arr)
        if tq.size == 0:
            return np.empty(shape + (3,), dtype=np.float64)
        flat_orig = arr.reshape(-1)
        out_of_bounds = (flat_orig < self.t_start) | (flat_orig > self.t_end)

        if self.n_keyframes == 1:
            vel = np.zeros((tq.size, 3), dtype=np.float64)
        elif self._pos_spline is not None:
            vel = np.asarray(self._pos_spline(tq, 1), dtype=np.float64)
        else:
            dt = np.diff(self.times)
            seg_vel = np.diff(self.positions, axis=0) / dt[:, None]
            idx = np.searchsorted(self.times, tq, side="right") - 1
            idx = np.clip(idx, 0, len(seg_vel) - 1)
            vel = seg_vel[idx]

        if np.any(out_of_bounds):
            vel = vel.copy()
            vel[out_of_bounds] = 0.0

        if scalar:
            return vel[0]
        return vel.reshape(shape + (3,))

    def rotation_at(self, t) -> np.ndarray:
        """
        Evaluate 3x3 body-to-world rotation matrix at time(s) ``t``.

        Returns
        -------
        ndarray, shape ``(*np.shape(t), 3, 3)``, dtype float64
        """
        tq, shape, scalar = self._prepare_query_times(t)
        if tq.size == 0:
            return np.empty(shape + (3, 3), dtype=np.float64)
        if self.orientations is None:
            eye = np.eye(3, dtype=np.float64)
            if scalar:
                return eye
            return np.broadcast_to(eye, shape + (3, 3)).copy()
        if self._slerp is None:
            mat = self.orientations[0].as_matrix()
            if scalar:
                return mat.copy()
            return np.broadcast_to(mat, shape + (3, 3)).copy()

        mats = np.asarray(self._slerp(tq).as_matrix(), dtype=np.float64)
        if scalar:
            return mats[0]
        return mats.reshape(shape + (3, 3))

    def with_offset(
        self,
        local_offset,
        *,
        n_samples: Optional[int] = None,
    ) -> "Trajectory":
        """
        Return a new :py:class:`Trajectory` rigidly offset by ``local_offset``
        in the trajectory's body frame: ``p'(t) = p(t) + R(t) @ local_offset``.

        Useful for building rigid moving multi-microphone arrays (e.g., linear
        arrays, robot heads, or drones) that translate and rotate together.
        """
        off = np.asarray(local_offset, dtype=np.float64)
        if off.ndim != 1 or off.shape != (3,) or not np.all(np.isfinite(off)):
            raise ValueError(
                f"local_offset must be a finite 3D vector of shape (3,) (got {off.shape})."
            )
        if n_samples is not None:
            if (
                isinstance(n_samples, (bool, np.bool_))
                or not isinstance(n_samples, (int, np.integer))
                or int(n_samples) < 2
            ):
                raise ValueError(
                    f"n_samples must be an integer >= 2 (got {n_samples})."
                )
        if self.orientations is None or self.n_keyframes == 1:
            r0 = (
                np.eye(3)
                if self.orientations is None
                else self.orientations[0].as_matrix()
            )
            if n_samples is not None and self.n_keyframes > 1:
                t_new = np.linspace(self.t_start, self.t_end, int(n_samples))
                pos_new = self.position_at(t_new) + (r0 @ off)[None, :]
                return Trajectory(
                    times=t_new,
                    positions=pos_new,
                    orientations=None,
                    interpolation=self.interpolation,
                    outside=self.outside,
                )
            return Trajectory(
                times=self.times,
                positions=self.positions + (r0 @ off)[None, :],
                orientations=self.orientations,
                interpolation=self.interpolation,
                outside=self.outside,
            )

        # When rotating, densify keyframes if requested or if rotation per step
        # is large (> 5 deg) so the circular arc of the lever arm is accurate.
        q = self._quat_array
        assert q is not None
        dots = np.clip(np.abs(np.sum(q[:-1] * q[1:], axis=-1)), 0.0, 1.0)
        step_angles = 2.0 * np.arccos(dots)
        max_step = float(np.max(step_angles)) if step_angles.size > 0 else 0.0

        if n_samples is not None:
            t_new = np.linspace(self.t_start, self.t_end, int(n_samples))
        else:
            if max_step > np.radians(5.0):
                # Subdivide each segment to <= ~5 deg per interval.
                segs = []
                for i in range(self.n_keyframes - 1):
                    sub = max(1, int(math.ceil(step_angles[i] / np.radians(5.0))))
                    segs.append(
                        np.linspace(
                            self.times[i], self.times[i + 1], sub, endpoint=False
                        )
                    )
                segs.append(np.array([self.times[-1]], dtype=np.float64))
                t_new = np.concatenate(segs)
            else:
                t_new = self.times

        pos_new = self.position_at(t_new)
        rot_new = self.rotation_at(t_new)
        off_pos = pos_new + np.einsum("nij,j->ni", rot_new, off)
        interp_out = (
            self.interpolation
            if (
                max_step <= 1e-12
                or (self.interpolation == "linear" and self.n_keyframes > 2)
            )
            else ("cubic" if t_new.size >= 4 else self.interpolation)
        )
        return Trajectory(
            times=t_new,
            positions=off_pos,
            orientations=Rotation.from_matrix(rot_new),
            interpolation=interp_out,
            outside=self.outside,
        )

    @classmethod
    def linear(
        cls,
        start,
        end,
        duration: float,
        *,
        t_start: float = 0.0,
        orientation: OrientationInput = None,
        orient_along_velocity: bool = False,
        outside: str = "clamp",
    ) -> "Trajectory":
        """Construct a constant-velocity linear trajectory from ``start`` to ``end``."""
        dur = _check_real_scalar(duration, "duration")
        if dur <= 0.0:
            raise ValueError(f"duration must be > 0 (got {duration}).")
        t0 = _check_real_scalar(t_start, "t_start")
        p0 = np.asarray(start, dtype=np.float64)
        p1 = np.asarray(end, dtype=np.float64)
        if (
            p0.shape != (3,)
            or p1.shape != (3,)
            or not np.all(np.isfinite(p0))
            or not np.all(np.isfinite(p1))
        ):
            raise ValueError(
                "`start` and `end` must be finite 3D vectors of shape (3,)."
            )
        if orient_along_velocity and orientation is not None:
            raise ValueError(
                "Specify either `orientation` or `orient_along_velocity=True`, not both."
            )
        if orient_along_velocity:
            orientation = _rotation_from_tangent(p1 - p0)
        return cls(
            times=np.array([t0, t0 + dur], dtype=np.float64),
            positions=np.vstack([p0, p1]),
            orientations=orientation,
            interpolation="linear",
            outside=outside,
        )

    @classmethod
    def circular(
        cls,
        center,
        radius: float,
        duration: float,
        *,
        angular_velocity: Optional[float] = None,
        start_angle: float = 0.0,
        axis: str = "z",
        t_start: float = 0.0,
        n_keyframes: int = 64,
        orient_tangent: bool = False,
        outside: str = "clamp",
    ) -> "Trajectory":
        """
        Construct a circular trajectory around ``center`` in the plane
        perpendicular to ``axis`` (``'x'``, ``'y'``, or ``'z'``).

        Defaults to one full revolution (``2*pi / duration`` rad/s) when
        ``angular_velocity`` is ``None``.
        """
        dur = _check_real_scalar(duration, "duration")
        if dur <= 0.0:
            raise ValueError(f"duration must be > 0 (got {duration}).")
        rad = _check_real_scalar(radius, "radius")
        if rad < 0.0:
            raise ValueError(f"radius must be >= 0 (got {radius}).")
        t0 = _check_real_scalar(t_start, "t_start")
        phi0 = _check_real_scalar(start_angle, "start_angle")
        if (
            isinstance(n_keyframes, (bool, np.bool_))
            or not isinstance(n_keyframes, (int, np.integer))
            or int(n_keyframes) < 4
        ):
            raise ValueError(
                f"n_keyframes must be an integer >= 4 (got {n_keyframes})."
            )
        nk = int(n_keyframes)
        omega = (
            2.0 * math.pi / dur
            if angular_velocity is None
            else _check_real_scalar(angular_velocity, "angular_velocity")
        )
        if orient_tangent and abs(omega * dur) / (nk - 1) >= math.pi:
            raise ValueError(
                "n_keyframes is too small for orient_tangent=True: per-step "
                "rotation angle must be strictly less than pi rad to avoid "
                "SLERP direction reversal."
            )
        c = np.asarray(center, dtype=np.float64)
        if c.shape != (3,) or not np.all(np.isfinite(c)):
            raise ValueError("`center` must be a finite 3D vector of shape (3,).")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"`axis` must be 'x', 'y', or 'z' (got {axis!r}).")

        times = np.linspace(t0, t0 + dur, nk)
        angles = phi0 + omega * (times - t0)
        ca, sa = np.cos(angles), np.sin(angles)

        pos = np.broadcast_to(c, (nk, 3)).copy()
        tangents = np.zeros((nk, 3), dtype=np.float64)
        sign_w = 1.0 if omega >= 0.0 else -1.0
        if axis == "z":
            # Right-handed around +z: +x -> +y
            pos[:, 0] += rad * ca
            pos[:, 1] += rad * sa
            tangents[:, 0] = -sign_w * sa
            tangents[:, 1] = sign_w * ca
            up = np.array([0.0, 0.0, 1.0])
        elif axis == "y":
            # Right-handed around +y: +z -> +x (equivalently +x -> -z)
            pos[:, 0] += rad * ca
            pos[:, 2] -= rad * sa
            tangents[:, 0] = -sign_w * sa
            tangents[:, 2] = -sign_w * ca
            up = np.array([0.0, 1.0, 0.0])
        else:
            # Right-handed around +x: +y -> +z
            pos[:, 1] += rad * ca
            pos[:, 2] += rad * sa
            tangents[:, 1] = -sign_w * sa
            tangents[:, 2] = sign_w * ca
            up = np.array([1.0, 0.0, 0.0])

        orientations = (
            _rotation_from_tangent(tangents, up=up) if orient_tangent else None
        )
        return cls(
            times=times,
            positions=pos,
            orientations=orientations,
            interpolation="cubic",
            outside=outside,
        )

    @classmethod
    def from_callable(
        cls,
        pos_fn: Callable[[float], np.ndarray],
        duration: float,
        *,
        ori_fn: Optional[Callable[[float], object]] = None,
        dt: float = 0.005,
        t_start: float = 0.0,
        interpolation: str = "cubic",
        outside: str = "clamp",
    ) -> "Trajectory":
        """Sample a callable ``pos_fn(t) -> (3,)`` (and optional ``ori_fn(t)``) into a Trajectory."""
        dur = _check_real_scalar(duration, "duration")
        if dur <= 0.0:
            raise ValueError(f"duration must be > 0 (got {duration}).")
        dt_val = _check_real_scalar(dt, "dt")
        if dt_val <= 0.0:
            raise ValueError(f"dt must be > 0 (got {dt}).")
        t0 = _check_real_scalar(t_start, "t_start")

        n_steps = max(2, int(math.ceil(dur / dt_val)) + 1)
        times = np.linspace(t0, t0 + dur, n_steps)
        positions = np.stack(
            [np.asarray(pos_fn(float(ti)), dtype=np.float64) for ti in times], axis=0
        )

        orientations = None
        if ori_fn is not None:
            raw_oris = [ori_fn(float(ti)) for ti in times]
            if all(isinstance(o, Rotation) for o in raw_oris):
                orientations = Rotation.from_matrix(
                    np.stack([o.as_matrix() for o in raw_oris], axis=0)
                )
            elif all(isinstance(o, Rotation3D) for o in raw_oris):
                orientations = raw_oris
            else:
                orientations = np.stack(
                    [np.asarray(o, dtype=np.float64) for o in raw_oris], axis=0
                )

        return cls(
            times=times,
            positions=positions,
            orientations=orientations,
            interpolation=interpolation,
            outside=outside,
        )
