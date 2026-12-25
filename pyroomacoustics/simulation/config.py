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

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional, Union

import numpy as np

SeedLike = Union[
    None,
    int,
    Sequence[int],
    np.random.SeedSequence,
    np.random.BitGenerator,
    np.random.Generator,
]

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
        disp = float(self.max_rand_disp)
        if not math.isfinite(disp) or disp < 0.0:
            raise ValueError(
                "ISMConfig.max_rand_disp must be finite and >= 0 "
                f"(got {self.max_rand_disp})."
            )
        object.__setattr__(self, "max_rand_disp", disp)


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
        Maximum number of spherical directions used to bin incoming directional
        energy during ray tracing. Analytic directivities are discretized on a
        uniform sphere of this size. Measured directivities (e.g., SOFA HRTFs)
        use their native measurement grid when it has at most
        ``receiver_n_directions`` directions, and otherwise bin late-tail ray
        tracing energy onto the shared uniform sphere of this size (early ISM
        reflections always use the full measured resolution). Default: ``360``.
    """

    n_rays: Optional[int] = None
    receiver_radius: float = 0.5
    energy_thres: float = 1e-7
    time_thres: float = 10.0
    hist_bin_size: float = 0.004
    receiver_n_directions: int = 360

    def __post_init__(self):
        if self.n_rays is not None:
            n_val = int(self.n_rays)
            if n_val <= 0:
                raise ValueError(
                    f"RayTracingConfig.n_rays must be > 0 (got {self.n_rays})."
                )
            object.__setattr__(self, "n_rays", n_val)
        rr = float(self.receiver_radius)
        if not math.isfinite(rr) or rr <= 0.0:
            raise ValueError(
                "RayTracingConfig.receiver_radius must be finite and > 0 "
                f"(got {self.receiver_radius})."
            )
        et = float(self.energy_thres)
        if not math.isfinite(et) or et < 0.0:
            raise ValueError(
                "RayTracingConfig.energy_thres must be finite and >= 0 "
                f"(got {self.energy_thres})."
            )
        tt = float(self.time_thres)
        if not math.isfinite(tt) or tt <= 0.0:
            raise ValueError(
                "RayTracingConfig.time_thres must be finite and > 0 "
                f"(got {self.time_thres})."
            )
        hbs = float(self.hist_bin_size)
        if not math.isfinite(hbs) or hbs <= 0.0:
            raise ValueError(
                "RayTracingConfig.hist_bin_size must be finite and > 0 "
                f"(got {self.hist_bin_size})."
            )
        if int(self.receiver_n_directions) <= 0:
            raise ValueError(
                "RayTracingConfig.receiver_n_directions must be > 0 "
                f"(got {self.receiver_n_directions})."
            )
        object.__setattr__(self, "receiver_radius", rr)
        object.__setattr__(self, "energy_thres", et)
        object.__setattr__(self, "time_thres", tt)
        object.__setattr__(self, "hist_bin_size", hbs)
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
    octave_bands_n_fft : int or None, optional
        FFT size used to build the octave-band filterbank. When ``None``
        (default), ``512`` is used for standard full-octave bands (scaling up
        automatically if needed for very low ``octave_bands_base_freq`` or high
        ``fs``), and for 1/3-octave bands (``octave_bands_per_octave=3``) the
        smallest power of two ``>= 512`` providing at least two FFT bins across
        the narrowest band is chosen automatically (e.g., ``1024`` at 16 kHz
        and ``4096`` at 44.1/48 kHz for a 125 Hz base frequency).
    octave_bands_per_octave : int, optional
        Number of frequency bands per octave: ``1`` for standard full-octave
        bands (default) or ``3`` for 1/3-octave bands.
    """

    min_phase: bool = False
    frac_delay_length: int = 81
    sinc_lut_granularity: int = 20
    hpf_enable: bool = True
    hpf_fc: float = 10.0
    hpf_kwargs: Mapping[str, Any] = field(default_factory=lambda: _DEFAULT_HPF_KWARGS)
    octave_bands_base_freq: float = 125.0
    octave_bands_n_fft: Optional[int] = None
    octave_bands_per_octave: int = 1

    def __post_init__(self):
        fdl = int(self.frac_delay_length)
        if fdl < 1 or fdl % 2 == 0:
            raise ValueError(
                "RIRConfig.frac_delay_length must be a positive odd integer "
                f"(got {self.frac_delay_length})."
            )
        if int(self.sinc_lut_granularity) < 1:
            raise ValueError(
                "RIRConfig.sinc_lut_granularity must be >= 1 "
                f"(got {self.sinc_lut_granularity})."
            )
        hpf_fc = float(self.hpf_fc)
        if not math.isfinite(hpf_fc) or hpf_fc <= 0.0:
            raise ValueError(
                f"RIRConfig.hpf_fc must be finite and > 0 (got {self.hpf_fc})."
            )
        base_f = float(self.octave_bands_base_freq)
        if not math.isfinite(base_f) or base_f <= 0.0:
            raise ValueError(
                "RIRConfig.octave_bands_base_freq must be finite and > 0 "
                f"(got {self.octave_bands_base_freq})."
            )
        n_fft_val: Optional[int]
        if self.octave_bands_n_fft is None:
            n_fft_val = None
        else:
            if isinstance(self.octave_bands_n_fft, (bool, np.bool_)) or not isinstance(
                self.octave_bands_n_fft, (int, np.integer)
            ):
                raise TypeError(
                    "RIRConfig.octave_bands_n_fft must be an integer >= 2 or None "
                    f"(got {self.octave_bands_n_fft!r})."
                )
            n_fft_val = int(self.octave_bands_n_fft)
            if n_fft_val < 2:
                raise ValueError(
                    "RIRConfig.octave_bands_n_fft must be >= 2 "
                    f"(got {self.octave_bands_n_fft})."
                )
        if isinstance(self.octave_bands_per_octave, (bool, np.bool_)) or not isinstance(
            self.octave_bands_per_octave, (int, np.integer)
        ):
            raise TypeError(
                "RIRConfig.octave_bands_per_octave must be 1 or 3 "
                f"(got {self.octave_bands_per_octave!r})."
            )
        bpo = int(self.octave_bands_per_octave)
        if bpo not in (1, 3):
            raise ValueError(
                "RIRConfig.octave_bands_per_octave must be 1 (full octave) or "
                f"3 (1/3-octave) (got {self.octave_bands_per_octave})."
            )
        object.__setattr__(self, "min_phase", bool(self.min_phase))
        object.__setattr__(self, "frac_delay_length", fdl)
        object.__setattr__(self, "sinc_lut_granularity", int(self.sinc_lut_granularity))
        object.__setattr__(self, "hpf_enable", bool(self.hpf_enable))
        object.__setattr__(self, "hpf_fc", hpf_fc)
        object.__setattr__(self, "hpf_kwargs", MappingProxyType(dict(self.hpf_kwargs)))
        object.__setattr__(self, "octave_bands_base_freq", base_f)
        object.__setattr__(self, "octave_bands_n_fft", n_fft_val)
        object.__setattr__(self, "octave_bands_per_octave", bpo)

    def resolve_octave_bands_n_fft(self, fs: Union[int, float]) -> int:
        """
        Return the concrete FFT size for the octave-band filterbank at sampling
        rate ``fs``.
        """
        fs_val = float(fs)
        if not math.isfinite(fs_val) or fs_val <= 0.0:
            raise ValueError(f"`fs` must be finite and > 0 (got {fs}).")
        if self.octave_bands_n_fft is not None:
            return self.octave_bands_n_fft

        n_fft = 512
        div = self.octave_bands_per_octave
        if div == 3:
            # Ensure at least ~2 FFT bins across the narrowest 1/3-octave band.
            f1 = self.octave_bands_base_freq * (2.0 ** (1.0 / 3.0))
            min_bw = f1 * (2.0 ** (1.0 / 6.0) - 2.0 ** (-1.0 / 6.0))
            target = int(math.ceil(2.0 * fs_val / min_bw))
            while n_fft < target:
                n_fft *= 2
        return n_fft

    def build_octave_bands(self, fs: Union[int, float]):
        """
        Construct the :py:class:`~pyroomacoustics.acoustics.AntoniOctaveFilterBank`
        matching this configuration at sampling rate ``fs``.

        Raises ``ValueError`` if an explicitly provided ``octave_bands_n_fft``
        is too small to resolve every band with at least one non-empty FFT bin.
        """
        from ..acoustics import AntoniOctaveFilterBank

        fs_val = float(fs)
        if not math.isfinite(fs_val) or fs_val <= 0.0:
            raise ValueError(f"`fs` must be finite and > 0 (got {fs}).")
        if math.floor(math.log2(fs_val / self.octave_bands_base_freq)) < 1:
            raise ValueError(
                f"Sampling rate fs={fs} Hz is too low for "
                f"octave_bands_base_freq={self.octave_bands_base_freq} Hz "
                "(must satisfy fs >= 2 * octave_bands_base_freq)."
            )

        third = self.octave_bands_per_octave == 3
        n_fft = self.resolve_octave_bands_n_fft(fs_val)

        def _is_valid(bank) -> bool:
            bw = bank.get_bw()
            band_energy = np.sum(bank.filters**2, axis=0)
            return bool(np.all(bw > 0.0) and np.all(band_energy > 0.0))

        fb = AntoniOctaveFilterBank(
            fs=fs_val,
            n_fft=n_fft,
            base_frequency=self.octave_bands_base_freq,
            slope=0,
            third=third,
        )
        if _is_valid(fb):
            return fb

        # Auto-size up to the smallest valid power-of-2 when n_fft was not explicit;
        # otherwise report the exact minimum required FFT length.
        min_n_fft = max(2, 1 << int(math.ceil(math.log2(max(n_fft, 2)))))
        while True:
            fb_try = AntoniOctaveFilterBank(
                fs=fs_val,
                n_fft=min_n_fft,
                base_frequency=self.octave_bands_base_freq,
                slope=0,
                third=third,
            )
            if _is_valid(fb_try):
                if self.octave_bands_n_fft is None:
                    return fb_try
                raise ValueError(
                    f"RIRConfig.octave_bands_n_fft={n_fft} is too small for "
                    f"fs={fs} Hz with octave_bands_base_freq="
                    f"{self.octave_bands_base_freq} Hz and "
                    f"octave_bands_per_octave={self.octave_bands_per_octave} "
                    "(one or more low-frequency bands have zero FFT bins). "
                    f"Use octave_bands_n_fft=None (auto) or at least "
                    f"octave_bands_n_fft={min_n_fft}."
                )
            min_n_fft *= 2

    def __hash__(self) -> int:
        return hash(
            (
                self.min_phase,
                self.frac_delay_length,
                self.sinc_lut_granularity,
                self.hpf_enable,
                self.hpf_fc,
                tuple(sorted(self.hpf_kwargs.items())),
                self.octave_bands_base_freq,
                self.octave_bands_n_fft,
                self.octave_bands_per_octave,
            )
        )


@dataclass(frozen=True)
class DynamicConfig:
    r"""
    Configuration for dynamic (moving source / moving receiver) simulation.

    Parameters
    ----------
    update_rate : float, optional
        Control-rate frequency in Hz at which trajectories, retarded delays,
        visibility, and time-varying directivities are evaluated (default:
        ``200.0`` Hz, i.e., 5 ms hop).
    vdl_taps : int, optional
        Number of taps in the Kaiser-windowed sinc fractional Variable Delay
        Line (VDL) kernel. Must be an even integer ``>= 4`` (default: ``16``).
    vdl_lut_phases : int, optional
        Number of fractional-delay phase subdivisions in the VDL lookup table
        (default: ``1024``).
    visibility_fade_time : float, optional
        Duration (in seconds) of the raised-cosine smoothing window applied
        across BVH occlusion transitions (default: ``0.015`` s). Set to ``0.0``
        to disable smoothing.
    rt_max_dist : float, optional
        Spatial displacement threshold (in meters) triggering a new coarse
        ray-tracing anchor along moving trajectories (default: ``0.5`` m).
        Coarse-anchor RT equal-power crossfading is intended for diffuse late
        tails in hybrid ISM + RT mode (enable at least ``ISMConfig(max_order=0)``
        for coherent moving direct-sound propagation and Doppler).
    rt_max_angle : float, optional
        Angular rotation threshold (in degrees) triggering a new coarse
        ray-tracing anchor for directional moving transducers (default:
        ``20.0`` degrees).
    retarded_time_iters : int, optional
        Number of fixed-point iterations used to solve the retarded emission
        time ``t_e = t - d(t_e) / c`` for moving sources (default: ``3``).
    rt_hoa_order : int or None, optional
        Optional Ambisonics spherical harmonic order :math:`N \ge 1` (for
        example ``1`` for First-Order Ambisonics / FOA with 4 channels, or
        ``3`` for 3rd-order HOA with 16 channels) for dynamic diffuse ray
        tracing. When ``None`` (default), coarse spatial/angular RT anchors are
        synthesized directly per receiver channel and equal-power crossfaded.
        When an integer ``>= 1`` is given, diffuse RT is synthesized in the
        world frame as an order-``N`` Ambisonics field at spatial-only anchors
        (receiver rotations do not spawn extra RT anchors), rotated continuously
        at ``update_rate`` into each receiver's local frame via exact Wigner-D
        matrices, and decoded via Magnitude Least-Squares (MagLS) FIR filters
        for measured directivities (e.g., SOFA HRTFs) or exact analytical SH
        weights for omni, cardioid-family, and spherical-harmonic receivers.
    """

    update_rate: float = 200.0
    vdl_taps: int = 16
    vdl_lut_phases: int = 1024
    visibility_fade_time: float = 0.015
    rt_max_dist: float = 0.5
    rt_max_angle: float = 20.0
    retarded_time_iters: int = 3
    rt_hoa_order: Optional[int] = None

    def __post_init__(self):
        if isinstance(self.update_rate, (bool, np.bool_)):
            raise TypeError(
                f"DynamicConfig.update_rate must be a real number (got bool)."
            )
        ur = float(self.update_rate)
        if not math.isfinite(ur) or ur <= 0.0:
            raise ValueError(
                f"DynamicConfig.update_rate must be finite and > 0 (got {self.update_rate})."
            )
        if isinstance(self.vdl_taps, (bool, np.bool_)) or not isinstance(
            self.vdl_taps, (int, np.integer)
        ):
            raise TypeError(
                f"DynamicConfig.vdl_taps must be an even integer >= 4 (got {self.vdl_taps!r})."
            )
        vt = int(self.vdl_taps)
        if vt < 4 or vt % 2 != 0:
            raise ValueError(
                f"DynamicConfig.vdl_taps must be an even integer >= 4 (got {self.vdl_taps})."
            )
        if isinstance(self.vdl_lut_phases, (bool, np.bool_)) or not isinstance(
            self.vdl_lut_phases, (int, np.integer)
        ):
            raise TypeError(
                "DynamicConfig.vdl_lut_phases must be a positive integer "
                f"(got {self.vdl_lut_phases!r})."
            )
        vp = int(self.vdl_lut_phases)
        if vp < 1:
            raise ValueError(
                f"DynamicConfig.vdl_lut_phases must be >= 1 (got {self.vdl_lut_phases})."
            )
        if isinstance(self.visibility_fade_time, (bool, np.bool_)):
            raise TypeError(
                "DynamicConfig.visibility_fade_time must be a real number (got bool)."
            )
        vft = float(self.visibility_fade_time)
        if not math.isfinite(vft) or vft < 0.0:
            raise ValueError(
                "DynamicConfig.visibility_fade_time must be finite and >= 0 "
                f"(got {self.visibility_fade_time})."
            )
        if isinstance(self.rt_max_dist, (bool, np.bool_)):
            raise TypeError(
                "DynamicConfig.rt_max_dist must be a real number (got bool)."
            )
        rmd = float(self.rt_max_dist)
        if not math.isfinite(rmd) or rmd <= 0.0:
            raise ValueError(
                f"DynamicConfig.rt_max_dist must be finite and > 0 (got {self.rt_max_dist})."
            )
        if isinstance(self.rt_max_angle, (bool, np.bool_)):
            raise TypeError(
                "DynamicConfig.rt_max_angle must be a real number (got bool)."
            )
        rma = float(self.rt_max_angle)
        if not math.isfinite(rma) or rma <= 0.0:
            raise ValueError(
                f"DynamicConfig.rt_max_angle must be finite and > 0 (got {self.rt_max_angle})."
            )
        if isinstance(self.retarded_time_iters, (bool, np.bool_)) or not isinstance(
            self.retarded_time_iters, (int, np.integer)
        ):
            raise TypeError(
                "DynamicConfig.retarded_time_iters must be an integer >= 0 "
                f"(got {self.retarded_time_iters!r})."
            )
        rti = int(self.retarded_time_iters)
        if rti < 0:
            raise ValueError(
                "DynamicConfig.retarded_time_iters must be >= 0 "
                f"(got {self.retarded_time_iters})."
            )
        if self.rt_hoa_order is not None:
            if isinstance(self.rt_hoa_order, (bool, np.bool_)) or not isinstance(
                self.rt_hoa_order, (int, np.integer)
            ):
                raise TypeError(
                    "DynamicConfig.rt_hoa_order must be an integer >= 1 or None "
                    f"(got {self.rt_hoa_order!r})."
                )
            rho = int(self.rt_hoa_order)
            if rho < 1:
                raise ValueError(
                    "DynamicConfig.rt_hoa_order must be >= 1 or None "
                    f"(got {self.rt_hoa_order})."
                )
            object.__setattr__(self, "rt_hoa_order", rho)

        object.__setattr__(self, "update_rate", ur)
        object.__setattr__(self, "vdl_taps", vt)
        object.__setattr__(self, "vdl_lut_phases", vp)
        object.__setattr__(self, "visibility_fade_time", vft)
        object.__setattr__(self, "rt_max_dist", rmd)
        object.__setattr__(self, "rt_max_angle", rma)
        object.__setattr__(self, "retarded_time_iters", rti)
