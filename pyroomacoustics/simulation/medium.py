# Pure acoustic medium specification (decoupled from room geometry and globals)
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
"""Immutable acoustic medium properties (speed of sound and air absorption)."""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

from ..parameters import (
    _calculate_temperature,
    air_absorption_table,
    calculate_speed_of_sound,
)

DEFAULT_SPEED_OF_SOUND = 343.0
DEFAULT_PRESSURE_KPA = 100.0


@dataclass(frozen=True)
class Medium:
    """
    Immutable description of the acoustic propagation medium (air).

    This class never reads global ``pyroomacoustics.constants``. All defaults
    are explicit and self-contained.

    Parameters
    ----------
    c : float, optional
        Speed of sound in m/s. When ``None`` (default), computed from
        ``temperature`` and ``humidity``, or set to ``343.0`` m/s when neither
        is given.
    temperature : float, optional
        Air temperature in degrees Celsius.
    humidity : float, optional
        Relative humidity in percent (``0.0`` to ``100.0``).
    air_absorption : bool or array_like, optional
        If ``False`` (default), air absorption is disabled. If ``True``,
        octave-band air absorption coefficients are looked up from temperature
        and humidity. If an array-like of floats, those explicit coefficients
        are resampled onto the active octave bands.
    air_absorption_center_freqs : sequence of float, optional
        Center frequencies (Hz) corresponding to explicit ``air_absorption``
        coefficients. Ignored when ``air_absorption`` is a ``bool``.
    air_absorption_interp_kind : str, optional
        Interpolation mode passed to ``octave_bands`` when resampling explicit
        ``air_absorption`` coefficients (default: ``"linear"``).
    """

    c: Optional[float] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    air_absorption: Union[bool, Sequence[float], np.ndarray] = False
    air_absorption_center_freqs: Optional[Sequence[float]] = None
    air_absorption_interp_kind: str = "linear"

    def __post_init__(self):
        if self.c is not None:
            c_val = float(self.c)
            if not np.isfinite(c_val) or c_val <= 0.0:
                raise ValueError(f"Speed of sound `c` must be positive (got {self.c}).")
            object.__setattr__(self, "c", c_val)

        if self.humidity is not None:
            h_val = float(self.humidity)
            if not np.isfinite(h_val) or h_val < 0.0 or h_val > 100.0:
                raise ValueError(
                    f"Relative humidity must be in [0, 100] (got {self.humidity})."
                )
            object.__setattr__(self, "humidity", h_val)

        if self.temperature is not None:
            t_val = float(self.temperature)
            if not np.isfinite(t_val):
                raise ValueError(
                    f"Temperature must be finite (got {self.temperature})."
                )
            object.__setattr__(self, "temperature", t_val)

        if not isinstance(self.air_absorption, (bool, np.bool_)):
            coeffs = np.asarray(self.air_absorption, dtype=np.float64).copy()
            if coeffs.ndim != 1 or coeffs.size == 0:
                raise ValueError(
                    "Explicit `air_absorption` must be a non-empty 1D sequence."
                )
            if np.any(~np.isfinite(coeffs)) or np.any(coeffs < 0.0):
                raise ValueError(
                    "Explicit `air_absorption` coefficients must be finite and >= 0."
                )
            coeffs.setflags(write=False)
            object.__setattr__(self, "air_absorption", coeffs)

        if self.air_absorption_center_freqs is not None:
            freqs = tuple(float(f) for f in self.air_absorption_center_freqs)
            object.__setattr__(self, "air_absorption_center_freqs", freqs)

    @property
    def resolved_humidity(self) -> float:
        """Effective relative humidity in percent."""
        if self.humidity is not None:
            return self.humidity
        if self.temperature is None:
            return 0.3
        return 0.0

    @property
    def resolved_temperature(self) -> float:
        """Effective temperature in degrees Celsius."""
        if self.temperature is not None:
            return self.temperature
        base_c = DEFAULT_SPEED_OF_SOUND if self.c is None else self.c
        return float(_calculate_temperature(base_c, self.resolved_humidity))

    @property
    def speed_of_sound(self) -> float:
        """Effective speed of sound in m/s."""
        if self.c is not None:
            return self.c
        if self.temperature is None and self.humidity is None:
            return DEFAULT_SPEED_OF_SOUND
        return float(
            calculate_speed_of_sound(
                self.resolved_temperature,
                self.resolved_humidity,
                DEFAULT_PRESSURE_KPA,
            )
        )

    @property
    def has_air_absorption(self) -> bool:
        """True if air absorption is enabled."""
        if isinstance(self.air_absorption, (bool, np.bool_)):
            return bool(self.air_absorption)
        return True

    def get_air_absorption_coeffs(self, octave_bands) -> Optional[np.ndarray]:
        """
        Compute air absorption coefficients resampled onto ``octave_bands``.

        Returns ``None`` when air absorption is disabled.
        """
        if not self.has_air_absorption:
            return None

        if isinstance(self.air_absorption, (bool, np.bool_)):
            temp = self.resolved_temperature
            hum = self.resolved_humidity
            key = "10C_" if temp < 15.0 else "20C_"
            if hum < 50.0:
                key += "30-50%"
            elif hum < 70.0:
                key += "50-70%"
            else:
                key += "70-90%"
            return np.asarray(
                octave_bands(
                    coeffs=air_absorption_table[key],
                    center_freqs=air_absorption_table["center_freqs"],
                ),
                dtype=np.float64,
            )

        return np.asarray(
            octave_bands(
                coeffs=self.air_absorption,
                center_freqs=(
                    list(self.air_absorption_center_freqs)
                    if self.air_absorption_center_freqs is not None
                    else None
                ),
                interp_kind=self.air_absorption_interp_kind,
            ),
            dtype=np.float64,
        )
