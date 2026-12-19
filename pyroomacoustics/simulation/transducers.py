# Lightweight, immutable 3D acoustic transducers (signal-free)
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
"""Immutable 3D Source and Microphone specifications and input normalizers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

from ..directivities import Directivity
from .trajectory import Trajectory

PositionInput = Union[np.ndarray, Sequence[float], Trajectory]


def _validate_position_or_trajectory(
    position, label: str
) -> Union[np.ndarray, Trajectory]:
    if isinstance(position, Trajectory):
        return position
    arr = np.asarray(position, dtype=np.float64)
    if arr.ndim != 1 or arr.shape != (3,):
        raise ValueError(
            f"{label}.position must be a 1D 3D coordinate of shape (3,) or a Trajectory "
            f"(got shape {arr.shape})."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label}.position must contain only finite values.")
    out = arr.copy()
    out.setflags(write=False)
    return out


DirectivityInput = Union[None, Directivity, Sequence[Optional[Directivity]]]


def _normalize_directivity(directivity, label: str):
    if directivity is None or isinstance(directivity, Directivity):
        return directivity
    if isinstance(directivity, Sequence) and not isinstance(
        directivity, (str, bytes, bytearray, memoryview)
    ):
        if len(directivity) == 0:
            raise ValueError(f"{label}.directivity sequence cannot be empty.")
        items = []
        for idx, d in enumerate(directivity):
            if d is not None and not isinstance(d, Directivity):
                raise TypeError(
                    f"{label}.directivity[{idx}] must be a Directivity instance or None "
                    f"(got {type(d).__name__})."
                )
            items.append(d)
        return tuple(items)
    raise TypeError(
        f"{label}.directivity must be a Directivity instance, a sequence of "
        f"Directivity/None, or None (got {type(directivity).__name__})."
    )


@dataclass(frozen=True)
class Source:
    """
    Immutable 3D acoustic source specification (pure geometry + directivity).

    Audio waveforms and onset delays are intentionally decoupled from ``Source``
    and supplied at auralization time via :py:meth:`RIRResult.render`.

    Parameters
    ----------
    position : array_like of shape (3,) or Trajectory
        3D Cartesian coordinates ``[x, y, z]`` in meters, or a
        :py:class:`Trajectory` for a moving/rotating source.
    directivity : Directivity, sequence of Directivity or None, optional
        Source directivity pattern (``None`` for omnidirectional). Passing a
        non-empty sequence defines a multi-channel co-located source (e.g.,
        multi-orientation or multi-way source); each entry becomes one channel
        along the source axis of :py:class:`RIRResult` / :py:class:`DynamicResult`.
    name : str, optional
        Optional human-readable label.
    """

    position: Union[np.ndarray, Trajectory]
    directivity: DirectivityInput = None
    name: Optional[str] = None

    def __post_init__(self):
        pos = _validate_position_or_trajectory(self.position, "Source")
        norm_dir = _normalize_directivity(self.directivity, "Source")
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "directivity", norm_dir)

    @property
    def is_moving(self) -> bool:
        """True if this source has a :py:class:`Trajectory` position."""
        return isinstance(self.position, Trajectory)

    def position_at(self, t) -> np.ndarray:
        """Evaluate 3D position at time(s) ``t``."""
        if isinstance(self.position, Trajectory):
            return self.position.position_at(t)
        arr = np.asarray(t, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Query times must contain only finite values.")
        if arr.ndim == 0:
            return self.position.copy()
        return np.broadcast_to(self.position, arr.shape + (3,)).copy()

    def rotation_at(self, t) -> np.ndarray:
        """Evaluate 3x3 body-to-world rotation matrix at time(s) ``t``."""
        if isinstance(self.position, Trajectory):
            return self.position.rotation_at(t)
        arr = np.asarray(t, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Query times must contain only finite values.")
        eye = np.eye(3, dtype=np.float64)
        if arr.ndim == 0:
            return eye
        return np.broadcast_to(eye, arr.shape + (3, 3)).copy()

    @property
    def n_channels(self) -> int:
        """Number of co-located directional channels for this source."""
        return len(self.directivity) if isinstance(self.directivity, tuple) else 1

    @property
    def directivities(self) -> Tuple[Optional[Directivity], ...]:
        """Per-channel directivities as a tuple of length ``n_channels``."""
        if isinstance(self.directivity, tuple):
            return self.directivity
        return (self.directivity,)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Source):
            return NotImplemented
        if isinstance(self.position, Trajectory) and isinstance(
            other.position, Trajectory
        ):
            pos_eq = self.position == other.position
        elif isinstance(self.position, Trajectory) or isinstance(
            other.position, Trajectory
        ):
            return False
        else:
            pos_eq = bool(np.array_equal(self.position, other.position))
        return (
            pos_eq and self.directivity == other.directivity and self.name == other.name
        )

    def __hash__(self) -> int:
        pos_key = (
            self.position
            if isinstance(self.position, Trajectory)
            else tuple(self.position.tolist())
        )
        return hash((pos_key, self.directivity, self.name))


@dataclass(frozen=True)
class Microphone:
    """
    Immutable 3D microphone specification (pure geometry + directivity).

    Parameters
    ----------
    position : array_like of shape (3,) or Trajectory
        3D Cartesian coordinates ``[x, y, z]`` in meters, or a
        :py:class:`Trajectory` for a moving/rotating microphone (or rigid head).
    directivity : Directivity, sequence of Directivity or None, optional
        Microphone directivity pattern (``None`` for omnidirectional). Passing
        a non-empty sequence defines a multi-channel co-located receiver (e.g.,
        a binaural HRTF pair ``[dir_left, dir_right]``, coincident stereo pair,
        or FOA/HOA capsule ``[None, fig8_x, fig8_y, fig8_z]``); each entry
        becomes one channel along the microphone axis of :py:class:`RIRResult`
        / :py:class:`DynamicResult`.
    name : str, optional
        Optional human-readable label.
    """

    position: Union[np.ndarray, Trajectory]
    directivity: DirectivityInput = None
    name: Optional[str] = None

    def __post_init__(self):
        pos = _validate_position_or_trajectory(self.position, "Microphone")
        norm_dir = _normalize_directivity(self.directivity, "Microphone")
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "directivity", norm_dir)

    @property
    def is_moving(self) -> bool:
        """True if this microphone has a :py:class:`Trajectory` position."""
        return isinstance(self.position, Trajectory)

    def position_at(self, t) -> np.ndarray:
        """Evaluate 3D position at time(s) ``t``."""
        if isinstance(self.position, Trajectory):
            return self.position.position_at(t)
        arr = np.asarray(t, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Query times must contain only finite values.")
        if arr.ndim == 0:
            return self.position.copy()
        return np.broadcast_to(self.position, arr.shape + (3,)).copy()

    def rotation_at(self, t) -> np.ndarray:
        """Evaluate 3x3 body-to-world rotation matrix at time(s) ``t``."""
        if isinstance(self.position, Trajectory):
            return self.position.rotation_at(t)
        arr = np.asarray(t, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Query times must contain only finite values.")
        eye = np.eye(3, dtype=np.float64)
        if arr.ndim == 0:
            return eye
        return np.broadcast_to(eye, arr.shape + (3, 3)).copy()

    @property
    def n_channels(self) -> int:
        """Number of co-located directional channels for this microphone."""
        return len(self.directivity) if isinstance(self.directivity, tuple) else 1

    @property
    def directivities(self) -> Tuple[Optional[Directivity], ...]:
        """Per-channel directivities as a tuple of length ``n_channels``."""
        if isinstance(self.directivity, tuple):
            return self.directivity
        return (self.directivity,)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Microphone):
            return NotImplemented
        if isinstance(self.position, Trajectory) and isinstance(
            other.position, Trajectory
        ):
            pos_eq = self.position == other.position
        elif isinstance(self.position, Trajectory) or isinstance(
            other.position, Trajectory
        ):
            return False
        else:
            pos_eq = bool(np.array_equal(self.position, other.position))
        return (
            pos_eq and self.directivity == other.directivity and self.name == other.name
        )

    def __hash__(self) -> int:
        pos_key = (
            self.position
            if isinstance(self.position, Trajectory)
            else tuple(self.position.tolist())
        )
        return hash((pos_key, self.directivity, self.name))


SourcesInput = Union[
    Source, Trajectory, Sequence[Union[Source, Trajectory, Sequence[float]]], np.ndarray
]
MicrophonesInput = Union[
    Microphone,
    Trajectory,
    Sequence[Union[Microphone, Trajectory, Sequence[float]]],
    np.ndarray,
]


def _normalize_transducers(items, cls, other_cls, plural_name: str):
    if isinstance(items, cls):
        return (items,)
    if isinstance(items, Trajectory):
        return (cls(position=items),)
    if isinstance(items, other_cls):
        raise TypeError(
            f"Expected {cls.__name__} for `{plural_name}`, got {other_cls.__name__}."
        )

    # Handle sequences (including mixed sequences of `cls`, Trajectory, and 3D coords).
    if isinstance(items, Sequence) and not isinstance(
        items, (str, bytes, bytearray, memoryview)
    ):
        if len(items) == 0:
            raise ValueError(f"`{plural_name}` cannot be empty.")
        if any(isinstance(x, other_cls) for x in items):
            raise TypeError(
                f"`{plural_name}` cannot contain {other_cls.__name__} instances."
            )
        if any(isinstance(x, (cls, Trajectory)) for x in items):
            out = []
            for x in items:
                if isinstance(x, cls):
                    out.append(x)
                else:
                    out.append(cls(position=x))
            return tuple(out)

    # Numeric array-like: accept strictly (3,) or (N, 3) row-major.
    arr = np.asarray(items, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ValueError(
                f"A single {cls.__name__} coordinate must have shape (3,) "
                f"(got shape {arr.shape})."
            )
        return (cls(position=arr),)
    if arr.ndim == 2:
        if arr.shape[1] != 3 or arr.shape[0] < 1:
            raise ValueError(
                f"Multiple {plural_name} coordinates must have row-major shape "
                f"(N, 3) with N >= 1 (got shape {arr.shape})."
            )
        return tuple(cls(position=arr[i]) for i in range(arr.shape[0]))

    raise ValueError(
        f"`{plural_name}` must be a {cls.__name__}, a sequence of "
        f"{cls.__name__} instances, or a coordinate array of shape (3,) or "
        f"(N, 3) (got ndim={arr.ndim}, shape={arr.shape})."
    )


def normalize_sources(sources: SourcesInput) -> Tuple[Source, ...]:
    """
    Normalize source input into a tuple of :py:class:`Source` objects.

    Accepts a single :py:class:`Source` or :py:class:`Trajectory`, a sequence
    of :py:class:`Source` / :py:class:`Trajectory` / 3D coordinates, a single
    3D point of shape ``(3,)``, or a row-major array of shape ``(N, 3)``.
    """
    return _normalize_transducers(sources, Source, Microphone, "sources")


def normalize_microphones(mics: MicrophonesInput) -> Tuple[Microphone, ...]:
    """
    Normalize microphone input into a tuple of :py:class:`Microphone` objects.

    Accepts a single :py:class:`Microphone` or :py:class:`Trajectory`, a
    sequence of :py:class:`Microphone` / :py:class:`Trajectory` / 3D
    coordinates, a single 3D point of shape ``(3,)``, or a row-major array of
    shape ``(N, 3)``.
    """
    return _normalize_transducers(mics, Microphone, Source, "mics")
