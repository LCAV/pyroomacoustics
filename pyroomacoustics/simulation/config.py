# Typed, immutable simulation configuration dataclasses (zero global state)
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
"""Immutable configuration dataclasses for stateless room acoustics simulation."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional

_DEFAULT_HPF_KWARGS = MappingProxyType(
    {"n": 2, "rp": 5.0, "rs": 60.0, "type": "butter"}
)


@dataclass(frozen=True)
class ISMConfig:
    """
    Configuration for the Image Source Model (ISM).

    Parameters
    ----------
    max_order : int, optional
        Maximum reflection order (``0`` means direct path only). Default: ``3``.
    use_rand_ism : bool, optional
        If ``True``, apply small random displacements to image source positions
        to suppress sweeping echoes in symmetric rooms. Default: ``False``.
    max_rand_disp : float, optional
        Maximum per-axis displacement in meters when ``use_rand_ism=True``.
        Default: ``0.08``.
    """

    max_order: int = 3
    use_rand_ism: bool = False
    max_rand_disp: float = 0.08

    def __post_init__(self):
        if int(self.max_order) < 0:
            raise ValueError(
                f"ISMConfig.max_order must be >= 0 (got {self.max_order})."
            )
        object.__setattr__(self, "max_order", int(self.max_order))
        object.__setattr__(self, "use_rand_ism", bool(self.use_rand_ism))
        if self.max_rand_disp < 0.0:
            raise ValueError(
                f"ISMConfig.max_rand_disp must be >= 0 (got {self.max_rand_disp})."
            )
        object.__setattr__(self, "max_rand_disp", float(self.max_rand_disp))


@dataclass(frozen=True)
class RayTracingConfig:
    """
    Configuration for stochastic Ray Tracing (RT).

    Parameters
    ----------
    n_rays : int, optional
        Number of rays to launch per source. When ``None`` (default),
        automatically determined from room volume, receiver radius, speed of
        sound, and histogram bin size following Vorlaender (2008), Eq. (11.12).
    receiver_radius : float, optional
        Radius (in meters) of the spherical detector around each microphone.
        Default: ``0.5``.
    energy_thres : float, optional
        Relative ray energy threshold below which tracing terminates.
        Default: ``1e-7``.
    time_thres : float, optional
        Maximum ray travel time in seconds. Default: ``10.0``.
    hist_bin_size : float, optional
        Target time bin width (in seconds) of the energy histogram. Rounded
        down to an integer number of samples at the simulator sampling rate.
        Default: ``0.004``.
    receiver_n_directions : int, optional
        Number of spherical directions used to bin incoming directional energy
        for continuous/analytic microphone directivities during ray tracing.
        Measured directivities (e.g., SOFA) use their own direction grid
        instead. Default: ``720``.
    """

    n_rays: Optional[int] = None
    receiver_radius: float = 0.5
    energy_thres: float = 1e-7
    time_thres: float = 10.0
    hist_bin_size: float = 0.004
    receiver_n_directions: int = 720

    def __post_init__(self):
        if self.n_rays is not None:
            n_val = int(self.n_rays)
            if n_val <= 0:
                raise ValueError(
                    f"RayTracingConfig.n_rays must be > 0 (got {self.n_rays})."
                )
            object.__setattr__(self, "n_rays", n_val)
        if self.receiver_radius <= 0.0:
            raise ValueError(
                "RayTracingConfig.receiver_radius must be > 0 "
                f"(got {self.receiver_radius})."
            )
        if self.energy_thres < 0.0:
            raise ValueError(
                "RayTracingConfig.energy_thres must be >= 0 "
                f"(got {self.energy_thres})."
            )
        if self.time_thres <= 0.0:
            raise ValueError(
                f"RayTracingConfig.time_thres must be > 0 (got {self.time_thres})."
            )
        if self.hist_bin_size <= 0.0:
            raise ValueError(
                "RayTracingConfig.hist_bin_size must be > 0 "
                f"(got {self.hist_bin_size})."
            )
        if int(self.receiver_n_directions) <= 0:
            raise ValueError(
                "RayTracingConfig.receiver_n_directions must be > 0 "
                f"(got {self.receiver_n_directions})."
            )
        object.__setattr__(self, "receiver_radius", float(self.receiver_radius))
        object.__setattr__(self, "energy_thres", float(self.energy_thres))
        object.__setattr__(self, "time_thres", float(self.time_thres))
        object.__setattr__(self, "hist_bin_size", float(self.hist_bin_size))
        object.__setattr__(
            self, "receiver_n_directions", int(self.receiver_n_directions)
        )


@dataclass(frozen=True)
class RIRConfig:
    """
    Configuration for RIR synthesis, fractional-delay filtering, octave bands,
    and post-processing high-pass filtering.

    All defaults are explicit and never read ``pyroomacoustics.constants``.

    Parameters
    ----------
    min_phase : bool, optional
        Use minimum-phase octave-band filters when ``True`` (default: ``False``).
    frac_delay_length : int, optional
        Length in samples of the windowed-sinc fractional delay filter.
        Default: ``81``.
    sinc_lut_granularity : int, optional
        Number of look-up table points per integer sample interval for sinc
        interpolation. Default: ``20``.
    hpf_enable : bool, optional
        Apply a zero-phase high-pass filter to remove DC offset from ISM RIRs.
        Default: ``True``.
    hpf_fc : float, optional
        Cut-off frequency in Hz for the high-pass filter. Default: ``10.0``.
    hpf_kwargs : mapping, optional
        Keyword arguments forwarded to ``design_highpass_filter_sos``.
        Default: ``{"n": 2, "rp": 5.0, "rs": 60.0, "type": "butter"}``.
    octave_bands_base_freq : float, optional
        Center frequency (Hz) of the lowest octave band. Default: ``125.0``.
    octave_bands_n_fft : int, optional
        FFT size used to build the octave-band filterbank. Default: ``512``.
    octave_bands_keep_dc : bool, optional
        If ``True``, extend the lowest band down to DC. Default: ``False``.
    """

    min_phase: bool = False
    frac_delay_length: int = 81
    sinc_lut_granularity: int = 20
    hpf_enable: bool = True
    hpf_fc: float = 10.0
    hpf_kwargs: Mapping[str, Any] = field(default_factory=lambda: _DEFAULT_HPF_KWARGS)
    octave_bands_base_freq: float = 125.0
    octave_bands_n_fft: int = 512
    octave_bands_keep_dc: bool = False

    def __post_init__(self):
        if int(self.frac_delay_length) < 1:
            raise ValueError(
                "RIRConfig.frac_delay_length must be >= 1 "
                f"(got {self.frac_delay_length})."
            )
        if int(self.sinc_lut_granularity) < 1:
            raise ValueError(
                "RIRConfig.sinc_lut_granularity must be >= 1 "
                f"(got {self.sinc_lut_granularity})."
            )
        if self.hpf_fc <= 0.0:
            raise ValueError(f"RIRConfig.hpf_fc must be > 0 (got {self.hpf_fc}).")
        if self.octave_bands_base_freq <= 0.0:
            raise ValueError(
                "RIRConfig.octave_bands_base_freq must be > 0 "
                f"(got {self.octave_bands_base_freq})."
            )
        if int(self.octave_bands_n_fft) < 2:
            raise ValueError(
                "RIRConfig.octave_bands_n_fft must be >= 2 "
                f"(got {self.octave_bands_n_fft})."
            )
        object.__setattr__(self, "min_phase", bool(self.min_phase))
        object.__setattr__(self, "frac_delay_length", int(self.frac_delay_length))
        object.__setattr__(self, "sinc_lut_granularity", int(self.sinc_lut_granularity))
        object.__setattr__(self, "hpf_enable", bool(self.hpf_enable))
        object.__setattr__(self, "hpf_fc", float(self.hpf_fc))
        object.__setattr__(self, "hpf_kwargs", MappingProxyType(dict(self.hpf_kwargs)))
        object.__setattr__(
            self, "octave_bands_base_freq", float(self.octave_bands_base_freq)
        )
        object.__setattr__(self, "octave_bands_n_fft", int(self.octave_bands_n_fft))
        object.__setattr__(
            self, "octave_bands_keep_dc", bool(self.octave_bands_keep_dc)
        )
