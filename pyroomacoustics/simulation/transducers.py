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


def _validate_position_3d(position, label: str) -> np.ndarray:
    arr = np.asarray(position, dtype=np.float64)
    if arr.ndim != 1 or arr.shape != (3,):
        raise ValueError(
            f"{label}.position must be a 1D 3D coordinate of shape (3,) "
            f"(got shape {arr.shape})."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label}.position must contain only finite values.")
    out = arr.copy()
    out.setflags(write=False)
    return out


def _validate_directivity(directivity, label: str) -> None:
    if directivity is not None and not isinstance(directivity, Directivity):
        raise TypeError(
            f"{label}.directivity must be a Directivity instance or None "
            f"(got {type(directivity).__name__})."
        )


@dataclass(frozen=True)
class Source:
    """
    Immutable 3D acoustic source specification (pure geometry + directivity).

    Audio waveforms are intentionally decoupled from ``Source`` and supplied at
    auralization time via :py:meth:`RIRResult.render`.

    Parameters
    ----------
    position : array_like, shape (3,)
        3D Cartesian coordinates ``[x, y, z]`` in meters.
    directivity : Directivity, optional
        Source directivity pattern (``None`` for omnidirectional).
    delay : float, optional
        Default onset delay in seconds applied during ``RIRResult.render``.
        Default: ``0.0``.
    name : str, optional
        Optional human-readable label.
    """

    position: np.ndarray
    directivity: Optional[Directivity] = None
    delay: float = 0.0
    name: Optional[str] = None

    def __post_init__(self):
        pos = _validate_position_3d(self.position, "Source")
        _validate_directivity(self.directivity, "Source")
        delay_val = float(self.delay)
        if not np.isfinite(delay_val) or delay_val < 0.0:
            raise ValueError(
                f"Source.delay must be finite and >= 0 (got {self.delay})."
            )
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "delay", delay_val)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Source):
            return NotImplemented
        return (
            np.array_equal(self.position, other.position)
            and self.directivity == other.directivity
            and self.delay == other.delay
            and self.name == other.name
        )

    def __hash__(self) -> int:
        return hash(
            (tuple(self.position.tolist()), self.directivity, self.delay, self.name)
        )


@dataclass(frozen=True)
class Microphone:
    """
    Immutable 3D microphone specification (pure geometry + directivity).

    Parameters
    ----------
    position : array_like, shape (3,)
        3D Cartesian coordinates ``[x, y, z]`` in meters.
    directivity : Directivity, optional
        Microphone directivity pattern (``None`` for omnidirectional).
    name : str, optional
        Optional human-readable label.
    """

    position: np.ndarray
    directivity: Optional[Directivity] = None
    name: Optional[str] = None

    def __post_init__(self):
        pos = _validate_position_3d(self.position, "Microphone")
        _validate_directivity(self.directivity, "Microphone")
        object.__setattr__(self, "position", pos)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Microphone):
            return NotImplemented
        return (
            np.array_equal(self.position, other.position)
            and self.directivity == other.directivity
            and self.name == other.name
        )

    def __hash__(self) -> int:
        return hash((tuple(self.position.tolist()), self.directivity, self.name))


SourcesInput = Union[Source, Sequence[Source], np.ndarray, Sequence[Sequence[float]]]
MicrophonesInput = Union[
    Microphone, Sequence[Microphone], np.ndarray, Sequence[Sequence[float]]
]


def _normalize_transducers(items, cls, other_cls, plural_name: str):
    if isinstance(items, cls):
        return (items,)
    if isinstance(items, other_cls):
        raise TypeError(
            f"Expected {cls.__name__} for `{plural_name}`, got {other_cls.__name__}."
        )

    # Handle sequences (including mixed sequences of `cls` and 3D coordinate array-likes).
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        if len(items) == 0:
            raise ValueError(f"`{plural_name}` cannot be empty.")
        if any(isinstance(x, other_cls) for x in items):
            raise TypeError(
                f"`{plural_name}` cannot contain {other_cls.__name__} instances."
            )
        if any(isinstance(x, cls) for x in items):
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

    Accepts a single :py:class:`Source`, a sequence of :py:class:`Source`
    objects, a single 3D point of shape ``(3,)``, or a row-major array of shape
    ``(N, 3)``.
    """
    return _normalize_transducers(sources, Source, Microphone, "sources")


def normalize_microphones(mics: MicrophonesInput) -> Tuple[Microphone, ...]:
    """
    Normalize microphone input into a tuple of :py:class:`Microphone` objects.

    Accepts a single :py:class:`Microphone`, a sequence of
    :py:class:`Microphone` objects, a single 3D point of shape ``(3,)``, or a
    row-major array of shape ``(N, 3)``.
    """
    return _normalize_transducers(mics, Microphone, Source, "mics")
