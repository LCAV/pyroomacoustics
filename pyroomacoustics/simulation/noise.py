# Stateless modular background noise generators and SNR utilities
# Copyright (C) 2022-2026  Robin Scheibler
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
"""Stateless background noise generators (`WhiteNoise`, `ColoredNoise`, `DiffuseNoise`) and SNR utilities."""

import abc
import math
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy import signal as sp_signal
from scipy import special as sp_special

from ..directivities import CardioidFamily
from .config import SeedLike

if TYPE_CHECKING:
    from .result import RIRResult


def _is_directional_directivity(directivity) -> bool:
    """Return ``True`` if ``directivity`` is non-None and not omnidirectional."""
    if directivity is None:
        return False
    if (
        isinstance(directivity, CardioidFamily)
        and getattr(directivity, "_p", None) == 1.0
    ):
        return False
    return True


def _resolve_rng(seed: SeedLike) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def _check_real_scalar(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"`{name}` must be a real number (got {type(value).__name__}).")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"`{name}` must be finite (got {value!r}).")
    return val


def _check_channel_index(
    name: str, ref_channel: Optional[int], arr: np.ndarray
) -> Optional[int]:
    if ref_channel is None:
        return None
    if isinstance(ref_channel, bool) or not isinstance(ref_channel, (int, np.integer)):
        raise TypeError(
            f"`{name}` must be an integer or None (got {type(ref_channel).__name__})."
        )
    idx = int(ref_channel)
    if arr.ndim == 1:
        if idx != 0:
            raise IndexError(f"`{name}` must be 0 for a 1D signal (got {idx}).")
        return idx
    if arr.ndim == 2:
        if arr.shape[0] == 0:
            raise IndexError(f"`{name}` index {idx} out of range (empty).")
        if not (0 <= idx < arr.shape[0]):
            raise IndexError(
                f"`{name}` must be in [0, {arr.shape[0] - 1}] (got {idx})."
            )
        return idx
    raise ValueError(
        f"`{name}` is only supported for 1D or 2D arrays (got ndim={arr.ndim})."
    )


def _as_float_or_complex(signal) -> np.ndarray:
    arr = np.asarray(signal)
    if np.iscomplexobj(arr):
        return arr.astype(np.complex128, copy=False)
    return arr.astype(np.float64, copy=False)


def compute_rms(signal: np.ndarray) -> float:
    """
    Return the root-mean-square (RMS) magnitude of ``signal`` (real or complex),
    scaled to avoid intermediate overflow or underflow.
    """
    arr = _as_float_or_complex(signal)
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        return float("nan")
    flat = arr.ravel()
    if np.iscomplexobj(flat):
        max_abs = float(np.max(np.abs(flat)))
        if max_abs == 0.0:
            return 0.0
        scaled = flat / max_abs
        return float(
            max_abs * math.sqrt(float(np.mean(scaled.real**2 + scaled.imag**2)))
        )
    max_abs = float(np.max(np.abs(flat)))
    if max_abs == 0.0:
        return 0.0
    scaled = flat / max_abs
    return float(max_abs * math.sqrt(float(np.mean(scaled * scaled))))


def compute_power(signal: np.ndarray) -> float:
    """Return the mean squared magnitude (average power) of ``signal`` (real or complex)."""
    rms = compute_rms(signal)
    if not math.isfinite(rms):
        return float("nan")
    return float(rms * rms)


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    r"""
    Compute the Signal-to-Noise Ratio (SNR) in dB:

    .. math::

        \mathrm{SNR} = 10 \log_{10} \frac{\mathbb{E}[|s|^2]}{\mathbb{E}[|n|^2]}.

    Returns ``nan`` if both signal and noise have zero power (or non-finite
    values), ``-inf`` if signal power is zero with non-zero noise, and ``+inf``
    if noise power is zero with non-zero signal.
    """
    sig_rms = compute_rms(signal)
    noz_rms = compute_rms(noise)
    if not (math.isfinite(sig_rms) and math.isfinite(noz_rms)):
        return float("nan")
    if sig_rms == 0.0 and noz_rms == 0.0:
        return float("nan")
    if sig_rms == 0.0:
        return -float("inf")
    if noz_rms == 0.0:
        return float("inf")
    return float(20.0 * (math.log10(sig_rms) - math.log10(noz_rms)))


def scale_signal(
    signal: np.ndarray,
    reference: np.ndarray,
    snr_db: float,
    *,
    ref_channel: Optional[int] = None,
) -> np.ndarray:
    r"""
    Scale ``signal`` so that its SNR with respect to ``reference`` equals ``snr_db``:

    .. math::

        \mathrm{SNR} = 10 \log_{10} \frac{\mathbb{E}[|\text{scaled}|^2]}{\mathbb{E}[|\text{reference}|^2]}.

    When ``ref_channel`` is given for a 2D ``(n_channels, n_samples)`` array,
    power is measured on that channel and the same scalar gain is applied to
    all channels so inter-channel level differences and spatial coherence are
    preserved.
    """
    snr_val = _check_real_scalar("snr_db", snr_db)
    sig = _as_float_or_complex(signal)
    ref = _as_float_or_complex(reference)
    if not np.all(np.isfinite(sig)):
        raise ValueError("`signal` must contain only finite values.")
    if not np.all(np.isfinite(ref)):
        raise ValueError("`reference` must contain only finite values.")

    ch = _check_channel_index("ref_channel", ref_channel, sig)
    if ch is not None:
        _check_channel_index("ref_channel", ch, ref)

    sig_meas = sig[ch] if (ch is not None and sig.ndim == 2) else sig
    ref_meas = ref[ch] if (ch is not None and ref.ndim == 2) else ref

    sig_rms = compute_rms(sig_meas)
    ref_rms = compute_rms(ref_meas)
    if sig_rms == 0.0:
        raise ValueError("Cannot scale a zero-energy signal to a target SNR.")
    if ref_rms == 0.0:
        raise ValueError(
            "Cannot compute SNR scaling with respect to a zero-energy reference signal."
        )

    try:
        snr_factor = 10.0 ** (snr_val / 20.0)
    except OverflowError as exc:
        raise ValueError(
            f"`snr_db`={snr_val} overflows float64 scaling factor."
        ) from exc
    gain = (ref_rms / sig_rms) * snr_factor
    if not math.isfinite(gain):
        raise ValueError(f"SNR scaling factor overflowed for snr_db={snr_val}.")
    return sig * gain


def mix_signal_noise(
    signal: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    *,
    scale_noise: bool = True,
    ref_channel: Optional[int] = None,
) -> np.ndarray:
    """
    Mix ``signal`` and ``noise`` at a target ``snr_db`` (in dB).

    Parameters
    ----------
    signal : ndarray
        Clean signal array of shape ``(n_samples,)`` or ``(n_channels, n_samples)``.
    noise : ndarray
        Noise array with the same shape as ``signal``.
    snr_db : float
        Target signal-to-noise ratio in dB.
    scale_noise : bool, optional
        If ``True`` (default), scale ``noise`` to meet ``snr_db`` while leaving
        ``signal`` untouched. If ``False``, scale ``signal`` instead.
    ref_channel : int, optional
        Optional channel index on which to measure SNR for multi-channel arrays.

    Returns
    -------
    ndarray
        Additive mixture ``signal + scaled_noise`` (or ``scaled_signal + noise``).
    """
    snr_val = _check_real_scalar("snr_db", snr_db)
    sig = _as_float_or_complex(signal)
    noz = _as_float_or_complex(noise)
    if sig.shape != noz.shape:
        raise ValueError(
            f"`signal` and `noise` must have the same shape "
            f"(got {sig.shape} vs {noz.shape})."
        )
    if scale_noise:
        noz = scale_signal(noz, sig, -snr_val, ref_channel=ref_channel)
    else:
        sig = scale_signal(sig, noz, snr_val, ref_channel=ref_channel)
    return sig + noz


class Noise(abc.ABC):
    """
    Abstract base class for stateless background noise generators.

    At most one of ``snr``, ``rms``, or ``level_db`` may be specified:

    - ``snr``: target SNR in dB relative to the reference clean signal
      (optionally measured at ``ref_mic`` while applying one scalar gain across
      all channels).
    - ``rms``: absolute linear RMS amplitude (independent of signal level).
    - ``level_db``: absolute RMS amplitude in dB (``10 ** (level_db / 20)``).
    - All ``None``: unit RMS (``rms = 1.0``).
    """

    def __init__(
        self,
        *,
        snr: Optional[float] = None,
        rms: Optional[float] = None,
        level_db: Optional[float] = None,
        ref_mic: Optional[int] = None,
    ):
        n_set = sum(x is not None for x in (snr, rms, level_db))
        if n_set > 1:
            raise ValueError(
                "At most one of `snr`, `rms`, or `level_db` may be specified."
            )

        self.snr: Optional[float] = (
            _check_real_scalar("snr", snr) if snr is not None else None
        )
        if rms is not None:
            rms_val = _check_real_scalar("rms", rms)
            if rms_val < 0.0:
                raise ValueError(f"`rms` must be >= 0 (got {rms!r}).")
            self.rms: Optional[float] = rms_val
        else:
            self.rms = None
        self.level_db: Optional[float] = (
            _check_real_scalar("level_db", level_db) if level_db is not None else None
        )

        if ref_mic is not None:
            if self.snr is None:
                raise ValueError("`ref_mic` can only be set when `snr` is specified.")
            if isinstance(ref_mic, bool) or not isinstance(ref_mic, (int, np.integer)):
                raise TypeError(
                    f"`ref_mic` must be an integer or None (got {type(ref_mic).__name__})."
                )
            ref_mic_val = int(ref_mic)
            if ref_mic_val < 0:
                raise ValueError(f"`ref_mic` must be >= 0 (got {ref_mic_val}).")
            self.ref_mic: Optional[int] = ref_mic_val
        else:
            self.ref_mic = None

    def _level_repr_parts(self):
        parts = []
        if self.snr is not None:
            parts.append(f"snr={self.snr!r}")
        if self.rms is not None:
            parts.append(f"rms={self.rms!r}")
        if self.level_db is not None:
            parts.append(f"level_db={self.level_db!r}")
        if self.ref_mic is not None:
            parts.append(f"ref_mic={self.ref_mic!r}")
        return parts

    def _level_eq(self, other: "Noise") -> bool:
        return (
            self.snr == other.snr
            and self.rms == other.rms
            and self.level_db == other.level_db
            and self.ref_mic == other.ref_mic
        )

    def _scale_noise(
        self, raw_noise: np.ndarray, reference: Optional[np.ndarray]
    ) -> np.ndarray:
        if raw_noise.size == 0:
            return raw_noise

        if self.snr is not None:
            if reference is None:
                raise ValueError("A reference signal is required when `snr` is set.")
            return scale_signal(
                raw_noise, reference, -self.snr, ref_channel=self.ref_mic
            )

        if self.rms is not None:
            target_rms = self.rms
        elif self.level_db is not None:
            try:
                target_rms = 10.0 ** (self.level_db / 20.0)
            except OverflowError as exc:
                raise ValueError(
                    f"`level_db`={self.level_db} overflows float64 RMS."
                ) from exc
        else:
            target_rms = 1.0

        if target_rms == 0.0:
            return np.zeros_like(raw_noise)

        cur_rms = compute_rms(raw_noise)
        if cur_rms == 0.0:
            raise ValueError(
                "Generated noise has zero energy and cannot be scaled to "
                f"target RMS {target_rms}."
            )
        return raw_noise * (target_rms / cur_rms)

    def _validate_context(
        self,
        shape: Tuple[int, ...],
        *,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> None:
        """Validate generator-specific context before synthesis (runs even if empty)."""
        return None

    @abc.abstractmethod
    def _generate_raw(
        self,
        shape: Tuple[int, ...],
        *,
        rng: np.random.Generator,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> np.ndarray:
        """Synthesize unscaled noise with the requested ``shape``."""
        raise NotImplementedError

    def generate(
        self,
        signal: np.ndarray,
        *,
        mic_positions: Optional[np.ndarray] = None,
        fs: Optional[float] = None,
        speed_of_sound: Optional[float] = None,
        has_directional_mics: Optional[bool] = None,
        rir_result: Optional["RIRResult"] = None,
        seed: SeedLike = None,
    ) -> np.ndarray:
        """
        Generate background noise matching the shape of ``signal``.

        Parameters
        ----------
        signal : ndarray, shape (n_samples,) or (n_mics, n_samples)
            Clean real-valued signal array determining the output shape and
            (when ``snr`` is set) the reference signal level.
        mic_positions : array_like, shape (n_mics, 3), optional
            3D microphone coordinates (used by spatially coherent noises such
            as :py:class:`DiffuseNoise`). Falls back to ``rir_result.mic_positions``.
        fs : float, optional
            Sampling frequency in Hz. Falls back to ``rir_result.fs``.
        speed_of_sound : float, optional
            Speed of sound in m/s. Falls back to ``rir_result.speed_of_sound``.
        has_directional_mics : bool, optional
            Whether any microphone has a non-omnidirectional directivity. Falls
            back to ``rir_result.has_directional_mics``.
        rir_result : RIRResult, optional
            Optional simulation result supplying ``mic_positions``, ``fs``,
            ``speed_of_sound``, and ``has_directional_mics``.
        seed : int, SeedSequence, Generator, or None, optional
            Explicit seed or ``np.random.Generator`` (never uses global RNG).

        Returns
        -------
        ndarray, dtype float64
            Generated noise array with the same shape as ``signal``.
        """
        raw_sig = np.asarray(signal)
        if np.iscomplexobj(raw_sig):
            raise TypeError("`signal` must be a real-valued array (got complex dtype).")
        sig = raw_sig.astype(np.float64, copy=False)
        if sig.ndim not in (1, 2):
            raise ValueError(
                f"`signal` must be 1D (n_samples,) or 2D (n_mics, n_samples) "
                f"(got shape {sig.shape})."
            )
        if not np.all(np.isfinite(sig)):
            raise ValueError("`signal` must contain only finite values.")
        if self.ref_mic is not None:
            _check_channel_index("ref_mic", self.ref_mic, sig)

        if rir_result is not None:
            if mic_positions is None:
                mic_positions = rir_result.mic_positions
            if fs is None:
                fs = rir_result.fs
            if speed_of_sound is None:
                speed_of_sound = rir_result.speed_of_sound
            if has_directional_mics is None:
                has_directional_mics = rir_result.has_directional_mics

        if has_directional_mics is None:
            has_directional_mics = False

        self._validate_context(
            sig.shape,
            mic_positions=mic_positions,
            fs=fs,
            speed_of_sound=speed_of_sound,
            has_directional_mics=bool(has_directional_mics),
        )

        if sig.size == 0:
            return np.zeros(sig.shape, dtype=np.float64)

        rng = _resolve_rng(seed)
        raw = self._generate_raw(
            sig.shape,
            rng=rng,
            mic_positions=mic_positions,
            fs=fs,
            speed_of_sound=speed_of_sound,
            has_directional_mics=bool(has_directional_mics),
        )
        return self._scale_noise(raw, sig)


class WhiteNoise(Noise):
    """
    Spatially and temporally uncorrelated white Gaussian noise.

    Parameters
    ----------
    snr : float, optional
        Target SNR in dB relative to the clean signal (mutually exclusive with
        ``rms`` and ``level_db``).
    rms : float, optional
        Absolute linear RMS amplitude (mutually exclusive with ``snr`` and
        ``level_db``).
    level_db : float, optional
        Absolute RMS amplitude in dB (mutually exclusive with ``snr`` and
        ``rms``).
    ref_mic : int, optional
        Optional reference microphone index when ``snr`` is specified.
    """

    def __init__(
        self,
        snr: Optional[float] = None,
        *,
        rms: Optional[float] = None,
        level_db: Optional[float] = None,
        ref_mic: Optional[int] = None,
    ):
        super().__init__(snr=snr, rms=rms, level_db=level_db, ref_mic=ref_mic)

    def __repr__(self) -> str:
        return f"WhiteNoise({', '.join(self._level_repr_parts())})"

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self._level_eq(other)

    def _generate_raw(
        self,
        shape: Tuple[int, ...],
        *,
        rng: np.random.Generator,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> np.ndarray:
        return rng.standard_normal(size=shape)


class ColoredNoise(Noise):
    r"""
    Spatially uncorrelated power-law colored noise with PSD :math:`S(f) \propto 1 / f^\beta`.

    Common values of ``beta``:

    - ``beta = 0.0``: white noise (flat PSD)
    - ``beta = 1.0``: pink / flicker noise (-3 dB/octave)
    - ``beta = 2.0``: brown / Brownian / red noise (-6 dB/octave)
    - ``beta = -1.0``: blue noise (+3 dB/octave)
    - ``beta = -2.0``: violet noise (+6 dB/octave)

    Parameters
    ----------
    beta : float, optional
        Power-law spectral exponent :math:`\beta` (default: ``1.0``, pink noise).
    snr : float, optional
        Target SNR in dB relative to the clean signal.
    f_min : float, optional
        Optional low-frequency roll-off in Hz below which the spectral gain is
        clamped to ``f_min`` (requires ``fs`` to be passed to ``generate()``).
    rms : float, optional
        Absolute linear RMS amplitude.
    level_db : float, optional
        Absolute RMS amplitude in dB.
    ref_mic : int, optional
        Optional reference microphone index when ``snr`` is specified.
    """

    def __init__(
        self,
        beta: float = 1.0,
        snr: Optional[float] = None,
        *,
        f_min: Optional[float] = None,
        rms: Optional[float] = None,
        level_db: Optional[float] = None,
        ref_mic: Optional[int] = None,
    ):
        super().__init__(snr=snr, rms=rms, level_db=level_db, ref_mic=ref_mic)
        self.beta: float = _check_real_scalar("beta", beta)
        if f_min is not None:
            f_min_val = _check_real_scalar("f_min", f_min)
            if f_min_val <= 0.0:
                raise ValueError(f"`f_min` must be strictly positive (got {f_min!r}).")
            self.f_min: Optional[float] = f_min_val
        else:
            self.f_min = None

    def __repr__(self) -> str:
        parts = [f"beta={self.beta!r}"]
        if self.f_min is not None:
            parts.append(f"f_min={self.f_min!r}")
        parts.extend(self._level_repr_parts())
        return f"ColoredNoise({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return (
            self.beta == other.beta
            and self.f_min == other.f_min
            and self._level_eq(other)
        )

    def _validate_context(
        self,
        shape: Tuple[int, ...],
        *,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> None:
        if self.f_min is not None:
            if fs is None:
                raise ValueError(
                    "`fs` is required when `f_min` is set on ColoredNoise."
                )
            fs_val = _check_real_scalar("fs", fs)
            if fs_val <= 0.0:
                raise ValueError(f"`fs` must be strictly positive (got {fs!r}).")

    def _generate_raw(
        self,
        shape: Tuple[int, ...],
        *,
        rng: np.random.Generator,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> np.ndarray:
        n_samples = shape[-1]
        white = rng.standard_normal(size=shape)
        if self.beta == 0.0 or n_samples <= 1:
            return white

        if self.f_min is not None:
            fs_val = _check_real_scalar("fs", fs)
            freqs = sp_fft.rfftfreq(n_samples, d=1.0 / fs_val)
        else:
            freqs = sp_fft.rfftfreq(n_samples, d=1.0)

        spec = sp_fft.rfft(white, axis=-1)
        gain = np.zeros_like(freqs)
        if freqs.shape[0] > 1:
            f_eff = (
                np.maximum(freqs[1:], self.f_min)
                if self.f_min is not None
                else freqs[1:]
            )
            # Normalize frequency ratio to [<=1] before exponentiation to prevent overflow.
            f_ref = float(f_eff[-1]) if self.beta < 0.0 else float(f_eff[0])
            ratio = f_eff / f_ref
            gain[1:] = ratio ** (-0.5 * self.beta)

        return sp_fft.irfft(spec * gain, n=n_samples, axis=-1)


def _dist_matrix(coords: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance matrix of shape ``(M, M)`` for row-major ``(M, D)`` coords."""
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


def _evd_factor(coh: np.ndarray) -> np.ndarray:
    """Symmetric eigendecomposition square-root factor ``G`` with ``G @ G^H == coh``."""
    eigval, eigvec = np.linalg.eigh(coh)
    eigval = np.maximum(eigval, 0.0)
    return eigvec * np.sqrt(eigval[..., None, :])


def _spectral_smoothing(factors: np.ndarray) -> np.ndarray:
    """
    Orthogonal Procrustes smoothing across adjacent frequency bins so that
    ``G_f' @ (G_f')^H == G_f @ G_f^H`` while minimizing ``||G_f' - G_{f-1}'||_F``.
    """
    out = np.empty_like(factors)
    out[0] = factors[0]
    for f in range(1, factors.shape[0]):
        m_mat = factors[f].conj().T @ out[f - 1]
        u_mat, _, vh_mat = np.linalg.svd(m_mat)
        q_mat = u_mat @ vh_mat
        out[f] = factors[f] @ q_mat
    return out


class DiffuseNoise(Noise):
    r"""
    Spatially coherent isotropic diffuse noise field generator (Habets et al.,
    2008; Mirabilii et al., 2021).

    Synthesizes multi-channel noise matching the theoretical spatial coherence
    matrix for an array of omnidirectional microphones:

    - ``field="spherical"`` (3D isotropic diffuse field):

      .. math::

          \Gamma_{ij}(f) = \frac{\sin(2 \pi f d_{ij} / c)}{2 \pi f d_{ij} / c}
                         = \operatorname{sinc}(2 f d_{ij} / c), \quad
          d_{ij} = \|\mathbf{r}_i - \mathbf{r}_j\|_2

    - ``field="cylindrical"`` (2D horizontal isotropic diffuse field in the XY
      plane, invariant along the z-axis):

      .. math::

          \Gamma_{ij}(f) = J_0(2 \pi f d_{ij}^{\mathrm{xy}} / c), \quad
          d_{ij}^{\mathrm{xy}} = \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2}

      Using the horizontal planar distance guarantees physical accuracy and
      positive semi-definiteness for arbitrary 3D microphone arrays.

    Parameters
    ----------
    snr : float, optional
        Target SNR in dB relative to the clean signal.
    field : {"spherical", "cylindrical"}, optional
        Diffuse field geometry (default: ``"spherical"``).
    signal : array_like, shape (T,), optional
        Optional 1D non-zero reference noise waveform whose STFT magnitude
        envelope shapes the diffuse noise (e.g., recorded babble or traffic noise).
    padding : {"none", "repeat", "reflect"}, optional
        How to pad ``signal`` when it is shorter than the target length
        (default: ``"none"``, zero-padding).
    n_fft : int, optional
        STFT FFT length (even integer ``>= 2``, default: ``512``).
    hop : int, optional
        STFT hop length in samples (must satisfy Hann COLA with ``hop < n_fft``;
        default: ``n_fft // 4``).
    use_cholesky : bool, optional
        If ``True``, use Cholesky factorization instead of eigendecomposition
        for non-DC frequency bins (falls back to EVD per singular bin). Default: ``False``.
    smooth_filters : bool, optional
        If ``True`` (default), apply orthogonal Procrustes spectral smoothing
        across frequency bins to reduce circular-convolution wrap-around artifacts.
    allow_directional : bool, optional
        By default (``False``), :py:class:`DiffuseNoise` raises ``ValueError``
        when ``has_directional_mics=True`` because analytical ``sinc`` / ``J0``
        coherence assumes omnidirectional microphones. Pass ``True`` to override.
    rms : float, optional
        Absolute linear RMS amplitude.
    level_db : float, optional
        Absolute RMS amplitude in dB.
    ref_mic : int, optional
        Optional reference microphone index when ``snr`` is specified.
    """

    def __init__(
        self,
        snr: Optional[float] = None,
        *,
        field: str = "spherical",
        signal: Optional[np.ndarray] = None,
        padding: str = "none",
        n_fft: int = 512,
        hop: Optional[int] = None,
        use_cholesky: bool = False,
        smooth_filters: bool = True,
        allow_directional: bool = False,
        rms: Optional[float] = None,
        level_db: Optional[float] = None,
        ref_mic: Optional[int] = None,
    ):
        super().__init__(snr=snr, rms=rms, level_db=level_db, ref_mic=ref_mic)
        if field not in ("spherical", "cylindrical"):
            raise ValueError(
                f"`field` must be 'spherical' or 'cylindrical' (got {field!r})."
            )
        if padding not in ("none", "repeat", "reflect"):
            raise ValueError(
                f"`padding` must be 'none', 'repeat', or 'reflect' (got {padding!r})."
            )
        if isinstance(n_fft, bool) or not isinstance(n_fft, (int, np.integer)):
            raise TypeError(f"`n_fft` must be an integer (got {type(n_fft).__name__}).")
        n_fft_val = int(n_fft)
        if n_fft_val < 2 or (n_fft_val % 2) != 0:
            raise ValueError(f"`n_fft` must be an even integer >= 2 (got {n_fft_val}).")

        if hop is None:
            hop_val = (n_fft_val // 4) if (n_fft_val % 4 == 0) else (n_fft_val // 2)
        else:
            if isinstance(hop, bool) or not isinstance(hop, (int, np.integer)):
                raise TypeError(f"`hop` must be an integer (got {type(hop).__name__}).")
            hop_val = int(hop)
            if not (1 <= hop_val < n_fft_val):
                raise ValueError(
                    f"`hop` must be in [1, {n_fft_val - 1}] (got {hop_val})."
                )
            if not sp_signal.check_COLA("hann", n_fft_val, n_fft_val - hop_val):
                raise ValueError(
                    f"`hop`={hop_val} does not satisfy the Hann COLA condition "
                    f"for n_fft={n_fft_val} (e.g., use n_fft // 2 or n_fft // 4)."
                )

        if signal is not None:
            raw_env = np.asarray(signal)
            if np.iscomplexobj(raw_env):
                raise TypeError("`signal` must be a real-valued 1D array.")
            sig_arr = raw_env.astype(np.float64, copy=True)
            if sig_arr.ndim != 1 or sig_arr.shape[0] == 0:
                raise ValueError(
                    f"`signal` must be a non-empty 1D array (got shape {sig_arr.shape})."
                )
            if not np.all(np.isfinite(sig_arr)):
                raise ValueError("`signal` must contain only finite values.")
            if compute_rms(sig_arr) == 0.0:
                raise ValueError("`signal` must have non-zero energy.")
            sig_arr.setflags(write=False)
            self.signal: Optional[np.ndarray] = sig_arr
        else:
            self.signal = None

        self.field: str = field
        self.padding: str = padding
        self.n_fft: int = n_fft_val
        self.hop: int = hop_val
        self.use_cholesky: bool = bool(use_cholesky)
        self.smooth_filters: bool = bool(smooth_filters)
        self.allow_directional: bool = bool(allow_directional)

    def __repr__(self) -> str:
        parts = [f"field={self.field!r}"]
        if self.n_fft != 512:
            parts.append(f"n_fft={self.n_fft!r}")
        default_hop = (self.n_fft // 4) if (self.n_fft % 4 == 0) else (self.n_fft // 2)
        if self.hop != default_hop:
            parts.append(f"hop={self.hop!r}")
        if self.signal is not None:
            parts.append(f"signal=<len {self.signal.shape[0]}>")
            if self.padding != "none":
                parts.append(f"padding={self.padding!r}")
        if self.use_cholesky:
            parts.append("use_cholesky=True")
        if not self.smooth_filters:
            parts.append("smooth_filters=False")
        if self.allow_directional:
            parts.append("allow_directional=True")
        parts.extend(self._level_repr_parts())
        return f"DiffuseNoise({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        sig_eq = (self.signal is None and other.signal is None) or (
            self.signal is not None
            and other.signal is not None
            and np.array_equal(self.signal, other.signal)
        )
        return (
            self.field == other.field
            and self.padding == other.padding
            and self.n_fft == other.n_fft
            and self.hop == other.hop
            and self.use_cholesky == other.use_cholesky
            and self.smooth_filters == other.smooth_filters
            and self.allow_directional == other.allow_directional
            and sig_eq
            and self._level_eq(other)
        )

    def _get_padded_signal(self, n_samples: int) -> np.ndarray:
        assert self.signal is not None
        slen = self.signal.shape[0]
        if slen >= n_samples:
            return self.signal[:n_samples]
        if self.padding == "none":
            out = np.zeros(n_samples, dtype=np.float64)
            out[:slen] = self.signal
            return out
        if self.padding == "repeat":
            reps = math.ceil(n_samples / slen)
            return np.tile(self.signal, reps)[:n_samples]
        # padding == "reflect"
        chunks = [
            self.signal if (i % 2 == 0) else self.signal[::-1]
            for i in range(math.ceil(n_samples / slen))
        ]
        return np.concatenate(chunks)[:n_samples]

    def _validate_and_unpack(
        self,
        shape: Tuple[int, ...],
        *,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> Tuple[np.ndarray, float, float]:
        if has_directional_mics and not self.allow_directional:
            raise ValueError(
                "DiffuseNoise assumes omnidirectional microphones (analytical "
                f"{self.field} coherence does not hold for directional sensors). "
                "Pass allow_directional=True to override."
            )

        is_1d = len(shape) == 1
        n_mics = 1 if is_1d else shape[0]

        if mic_positions is None:
            if n_mics == 1:
                mics = np.zeros((1, 3), dtype=np.float64)
            else:
                raise ValueError(
                    "DiffuseNoise requires `mic_positions` (shape (n_mics, 3)) "
                    "or `rir_result` with microphone coordinates."
                )
        else:
            mics = np.asarray(mic_positions, dtype=np.float64)
            if mics.ndim != 2 or mics.shape != (n_mics, 3):
                raise ValueError(
                    f"`mic_positions` must have shape ({n_mics}, 3) (got {mics.shape})."
                )
            if not np.all(np.isfinite(mics)):
                raise ValueError("`mic_positions` must contain only finite values.")

        if fs is None:
            raise ValueError(
                "DiffuseNoise requires `fs` (or `rir_result` with sampling rate)."
            )
        fs_val = _check_real_scalar("fs", fs)
        if fs_val <= 0.0:
            raise ValueError(f"`fs` must be strictly positive (got {fs!r}).")

        c_val = (
            343.0
            if speed_of_sound is None
            else _check_real_scalar("speed_of_sound", speed_of_sound)
        )
        if c_val <= 0.0:
            raise ValueError(
                f"`speed_of_sound` must be strictly positive (got {speed_of_sound!r})."
            )
        return mics, fs_val, c_val

    def _validate_context(
        self,
        shape: Tuple[int, ...],
        *,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> None:
        self._validate_and_unpack(
            shape,
            mic_positions=mic_positions,
            fs=fs,
            speed_of_sound=speed_of_sound,
            has_directional_mics=has_directional_mics,
        )

    def compute_coherence_theory(
        self,
        mic_positions: np.ndarray,
        fs: float,
        speed_of_sound: float = 343.0,
    ) -> np.ndarray:
        """
        Compute the theoretical diffuse-field spatial coherence matrix of shape
        ``(n_fft // 2 + 1, n_mics, n_mics)``.
        """
        mics = np.asarray(mic_positions, dtype=np.float64)
        if mics.ndim != 2 or mics.shape[1] != 3 or mics.shape[0] < 1:
            raise ValueError(
                "`mic_positions` must have row-major shape (n_mics, 3) "
                f"(got {mics.shape})."
            )
        if not np.all(np.isfinite(mics)):
            raise ValueError("`mic_positions` must contain only finite values.")
        fs_val = _check_real_scalar("fs", fs)
        c_val = _check_real_scalar("speed_of_sound", speed_of_sound)
        if fs_val <= 0.0:
            raise ValueError(f"`fs` must be strictly positive (got {fs!r}).")
        if c_val <= 0.0:
            raise ValueError(
                f"`speed_of_sound` must be strictly positive (got {speed_of_sound!r})."
            )

        freqs = np.arange(self.n_fft // 2 + 1, dtype=np.float64) * (fs_val / self.n_fft)

        if self.field == "spherical":
            dist = _dist_matrix(mics)  # 3D Euclidean distance (M, M)
            # np.sinc(x) == sin(pi * x) / (pi * x) => x = 2 * f * d / c gives
            # sin(2 * pi * f * d / c) / (2 * pi * f * d / c).
            return np.sinc(2.0 * freqs[:, None, None] * dist[None, :, :] / c_val)

        # field == "cylindrical": horizontal XY planar distance -> J_0(2 * pi * f * d_xy / c)
        dist_xy = _dist_matrix(mics[:, :2])
        return sp_special.j0(
            2.0 * np.pi * freqs[:, None, None] * dist_xy[None, :, :] / c_val
        )

    def make_filters(
        self,
        mic_positions: np.ndarray,
        fs: float,
        speed_of_sound: float = 343.0,
    ) -> np.ndarray:
        """
        Compute the frequency-domain spatial mixing matrices ``G`` of shape
        ``(n_fft // 2 + 1, n_mics, n_mics)`` satisfying ``G[f] @ G[f]^H == coh[f]``.
        """
        coh = self.compute_coherence_theory(mic_positions, fs, speed_of_sound)

        if self.use_cholesky:
            shaping = np.empty_like(coh)
            shaping[0] = _evd_factor(coh[0])  # DC bin is rank-1 (all ones)
            try:
                shaping[1:] = np.linalg.cholesky(coh[1:])
            except np.linalg.LinAlgError:
                # Fall back to EVD only on singular frequency bins.
                for f in range(1, coh.shape[0]):
                    try:
                        shaping[f] = np.linalg.cholesky(coh[f])
                    except np.linalg.LinAlgError:
                        shaping[f] = _evd_factor(coh[f])
        else:
            shaping = _evd_factor(coh)

        if self.smooth_filters and shaping.shape[0] > 1:
            shaping = _spectral_smoothing(shaping)

        return shaping

    def compute_coherence_empirical(
        self, noise: np.ndarray, fs: float = 1.0
    ) -> np.ndarray:
        """
        Estimate the empirical spatial coherence matrix of shape
        ``(n_fft // 2 + 1, n_mics, n_mics)`` from a generated noise signal
        ``(n_mics, n_samples)``.
        """
        arr = np.asarray(noise, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"`noise` must have non-empty shape (n_mics, n_samples) (got {arr.shape})."
            )
        fs_val = _check_real_scalar("fs", fs)
        if fs_val <= 0.0:
            raise ValueError(f"`fs` must be strictly positive (got {fs!r}).")

        _, _, spec = sp_signal.stft(
            arr,
            fs=fs_val,
            window="hann",
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop,
            boundary="zeros",
            padded=True,
        )  # (M, F, N_frames)
        coh_data = np.einsum("cfn,dfn->fcd", spec, spec.conj()) / spec.shape[-1]
        diag = np.sqrt(
            np.maximum(np.real(np.diagonal(coh_data, axis1=-2, axis2=-1)), 0.0)
        )
        denom = diag[..., :, None] * diag[..., None, :]
        out = np.zeros_like(coh_data)
        np.divide(coh_data, denom, out=out, where=denom > 0.0)
        return out

    def _generate_raw(
        self,
        shape: Tuple[int, ...],
        *,
        rng: np.random.Generator,
        mic_positions: Optional[np.ndarray],
        fs: Optional[float],
        speed_of_sound: Optional[float],
        has_directional_mics: bool,
    ) -> np.ndarray:
        mics, fs_val, c_val = self._validate_and_unpack(
            shape,
            mic_positions=mic_positions,
            fs=fs,
            speed_of_sound=speed_of_sound,
            has_directional_mics=has_directional_mics,
        )

        is_1d = len(shape) == 1
        n_mics = 1 if is_1d else shape[0]
        n_samples = shape[-1]

        shaping = self.make_filters(mics, fs_val, c_val)  # (F, M, M)

        # Synthesize independent time-domain white Gaussian noise and transform
        # to STFT so overlapping frames are phase-consistent (flat stationary
        # variance for any Hann COLA hop, including 50% overlap n_fft // 2).
        pad = self.n_fft
        if self.signal is None:
            synth_len = n_samples + 2 * pad
            white_td = rng.standard_normal(size=(n_mics, synth_len))
            _, _, noise_fd = sp_signal.stft(
                white_td,
                fs=fs_val,
                window="hann",
                nperseg=self.n_fft,
                noverlap=self.n_fft - self.hop,
                boundary="zeros",
                padded=True,
            )  # (M, F, N_frames)
            trim_start = pad
        else:
            padded_env = self._get_padded_signal(n_samples)
            if self.padding in ("repeat", "reflect"):
                # Pad envelope symmetrically/periodically by n_fft on both sides
                # to eliminate STFT boundary attenuation at t=0 and t=n_samples.
                mode = "wrap" if self.padding == "repeat" else "reflect"
                env_ext = np.pad(padded_env, (pad, pad), mode=mode)
                trim_start = pad
            else:
                env_ext = np.pad(padded_env, (pad, pad), mode="constant")
                trim_start = pad

            white_td = rng.standard_normal(size=(n_mics, env_ext.shape[0]))
            _, _, noise_fd = sp_signal.stft(
                white_td,
                fs=fs_val,
                window="hann",
                nperseg=self.n_fft,
                noverlap=self.n_fft - self.hop,
                boundary="zeros",
                padded=True,
            )
            _, _, env_spec = sp_signal.stft(
                env_ext,
                fs=fs_val,
                window="hann",
                nperseg=self.n_fft,
                noverlap=self.n_fft - self.hop,
                boundary="zeros",
                padded=True,
            )
            noise_fd *= np.abs(env_spec)[None, :, :]

        diffuse_fd = np.einsum("fcd,dfn->cfn", shaping, noise_fd)
        _, diffuse_td = sp_signal.istft(
            diffuse_fd,
            fs=fs_val,
            window="hann",
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop,
            boundary=True,
        )

        out = diffuse_td[:, trim_start : trim_start + n_samples]
        if out.shape[-1] < n_samples:
            buf = np.zeros((n_mics, n_samples), dtype=np.float64)
            buf[:, : out.shape[-1]] = out
            out = buf

        return out[0] if is_1d else np.ascontiguousarray(out, dtype=np.float64)
