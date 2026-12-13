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
"""Simulation result containers (`RIRResult`, `ISMPaths`) and signal rendering."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
from scipy import fft as sp_fft

from ..experimental import measure_rt60 as _measure_rt60


@dataclass
class ISMPaths:
    """
    Image source method (ISM) geometric paths for a single source.

    All coordinate arrays use the canonical row-major ``(..., 3)`` layout.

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
    """

    images: np.ndarray
    orders: np.ndarray
    orders_xyz: np.ndarray
    gen_walls: np.ndarray
    attenuations: np.ndarray
    visible_mics: np.ndarray
    source_directions: np.ndarray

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
        )


def _opt_array_equal(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return np.array_equal(a, b)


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
    fs : int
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
    source_delays : ndarray or None, shape (n_sources,)
        Default per-source onset delays in seconds copied from ``Source.delay``.
    """

    rirs: np.ndarray
    lengths: np.ndarray
    fs: int
    ism_rirs: Optional[np.ndarray] = None
    rt_rirs: Optional[np.ndarray] = None
    ism_paths: Optional[List[ISMPaths]] = None
    source_delays: Optional[np.ndarray] = None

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
            and _opt_array_equal(self.source_delays, other.source_delays)
        )

    @property
    def n_mics(self) -> int:
        return int(self.rirs.shape[0])

    @property
    def n_sources(self) -> int:
        return int(self.rirs.shape[1])

    @property
    def n_samples(self) -> int:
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

    def render(
        self,
        signals,
        *,
        delays: Optional[Sequence[float]] = None,
        snr: Optional[float] = None,
        sigma2_awgn: Optional[float] = None,
        ref_mic: int = 0,
        callback_mix: Optional[Callable] = None,
        callback_mix_kwargs: Optional[dict] = None,
        return_premix: bool = False,
        seed=None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Convolve dry source signals with the computed RIRs and mix at the
        microphones.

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
            Per-source onset delays in seconds. Defaults to
            ``self.source_delays`` (from ``Source.delay``) or zeros.
        snr : float, optional
            Target SNR in dB at ``ref_mic``. Normalizes each source's premix
            signal to unit std at ``ref_mic`` and adds AWGN with variance
            ``n_sources * 10**(-snr / 10)``. Ignored if ``callback_mix`` is set.
        sigma2_awgn : float, optional
            Variance of additive white Gaussian noise added to the mixed
            microphone signals (ignored when ``snr`` or ``callback_mix`` is set).
        ref_mic : int, optional
            Reference microphone index for ``snr`` normalization (default: ``0``).
        callback_mix : callable, optional
            Custom mixing callback accepting ``premix`` of shape
            ``(n_sources, n_mics, n_samples)`` and returning ``(n_mics, n_samples)``.
        callback_mix_kwargs : dict, optional
            Keyword arguments forwarded to ``callback_mix``.
        return_premix : bool, optional
            If ``True``, return ``(mixed, premix)`` instead of ``mixed``.
        seed : int, SeedSequence, Generator, or None, optional
            RNG seed or generator for AWGN noise.

        Returns
        -------
        mixed : ndarray, shape (n_mics, n_samples)
            Simulated microphone signals.
        premix : ndarray, shape (n_sources, n_mics, n_samples)
            Returned as second element of a tuple when ``return_premix=True``.
        """
        sig_list = self._normalize_signals(signals)
        M = self.n_mics
        S = self.n_sources

        if delays is None:
            if self.source_delays is not None:
                delay_arr = np.asarray(self.source_delays, dtype=np.float64)
            else:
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

        if sigma2_awgn is not None:
            sig2 = float(sigma2_awgn)
            if not np.isfinite(sig2) or sig2 < 0.0:
                raise ValueError(
                    f"`sigma2_awgn` must be finite and >= 0 (got {sigma2_awgn})."
                )
            sigma2_awgn = sig2

        if snr is not None:
            if not np.isfinite(float(snr)):
                raise ValueError(f"`snr` must be finite (got {snr}).")
            if not (0 <= ref_mic < M):
                raise ValueError(f"`ref_mic` must be in [0, {M - 1}] (got {ref_mic}).")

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

        eff_sigma2 = sigma2_awgn
        if callback_mix is not None:
            kwargs = {} if callback_mix_kwargs is None else callback_mix_kwargs
            mixed = callback_mix(premix, **kwargs)
            eff_sigma2 = None
        elif snr is not None:
            denom = np.std(premix[:, ref_mic, :], axis=1)
            active = denom > 0.0
            n_active = int(np.sum(active))
            if n_active == 0:
                raise ValueError(
                    f"Cannot normalize for snr={snr}: all sources have zero "
                    f"energy at ref_mic={ref_mic}."
                )
            premix[active] /= denom[active, None, None]
            mixed = np.sum(premix, axis=0)
            eff_sigma2 = (10.0 ** (-snr / 10.0)) * n_active
        else:
            mixed = np.sum(premix, axis=0)

        if eff_sigma2 is not None:
            rng = (
                seed
                if isinstance(seed, np.random.Generator)
                else np.random.default_rng(seed)
            )
            mixed = mixed + rng.normal(0.0, np.sqrt(eff_sigma2), size=mixed.shape)

        if return_premix:
            return mixed, premix
        return mixed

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
        seed=None,
    ):
        """Plot RIRs, transfer functions, or spectrograms via :py:func:`plot_rir`."""
        from .plotting import plot_rir

        return plot_rir(self, select=select, FD=FD, kind=kind, seed=seed)
