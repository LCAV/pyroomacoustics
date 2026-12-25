# Dynamic (moving source / receiver) scene builder and VDL + HRTF + RT renderer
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
"""Signal-independent dynamic simulation result (`DynamicResult`) and scene builder."""

import concurrent.futures
import math
from collections.abc import Iterator, Sequence
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.signal import fftconvolve

from .. import libroom
from ..directivities import Directivity
from ._dynamic_directivity import (
    _apply_time_varying_minphase_ir,
    _DynamicIRTrack,
    _RotatedDirectivity,
    rotate_directivity_for_anchor,
)
from ._dynamic_ism import (
    _assemble_ism_pair,
    _build_control_grid,
    _DynamicISMPair,
    _PairGeometry,
    _shoebox_lattice_paths,
    _trace_pair_general,
    _trace_pair_shoebox_or_anechoic,
    _validate_dynamic_directivities,
    _validate_moving_sources,
)
from ._dynamic_rt import (
    _DynamicHOARTData,
    _DynamicRTData,
    _eval_pos_clamped,
    _eval_rot_clamped,
    _render_hoa_rt_for_mic_tx,
    _render_rt_anchors,
    select_rt_anchor_times,
)
from .config import DynamicConfig, SeedLike
from .geometry import AnechoicGeometry, RoomGeometry, ShoeBoxGeometry
from .noise import DiffuseNoise, _is_directional_directivity, _resolve_rng
from .result import (
    NoiseInput,
    RenderResult,
    _add_noise_impl,
    _apply_zero_phase_hpf,
    _channel_slice,
    _normalize_noises,
    _validate_channel_counts,
    _validate_clean_mix,
)
from .transducers import Microphone, Source


def _validate_num_threads(num_threads: Optional[int], default: int) -> int:
    if num_threads is None:
        return default
    if isinstance(num_threads, (bool, np.bool_)) or not isinstance(
        num_threads, (int, np.integer)
    ):
        raise TypeError(
            f"`num_threads` must be an integer >= 1 or None (got {type(num_threads).__name__})."
        )
    val = int(num_threads)
    if val < 1:
        raise ValueError(f"`num_threads` must be >= 1 (got {val}).")
    return val


def _normalize_render_signals(
    signals, n_tx: int, delays, fs: float, duration: float
) -> Tuple[List[Optional[np.ndarray]], List[int], int]:
    """Validate and normalize input signals and onset delays for DynamicResult."""
    sig_list: List[Optional[np.ndarray]]
    if isinstance(signals, np.ndarray):
        if np.iscomplexobj(signals):
            raise TypeError("`signals` must be real-valued (got complex dtype).")
        if signals.ndim == 1:
            if n_tx != 1:
                raise ValueError(
                    f"1D signal provided, but DynamicResult has {n_tx} source channels."
                )
            sig_list = [np.asarray(signals, dtype=np.float64)]
        elif signals.ndim == 2:
            if signals.shape[0] != n_tx:
                raise ValueError(
                    f"2D signals array has {signals.shape[0]} rows, expected {n_tx}."
                )
            sig_list = [np.asarray(signals[s], dtype=np.float64) for s in range(n_tx)]
        else:
            raise ValueError(
                f"signals must be 1D, 2D, or a sequence of 1D arrays (got ndim={signals.ndim})."
            )
    elif isinstance(signals, Sequence) and not isinstance(
        signals, (str, bytes, bytearray, memoryview)
    ):
        if n_tx == 1 and len(signals) > 0 and np.isscalar(signals[0]):
            raw_arr = np.asarray(signals)
            if np.iscomplexobj(raw_arr):
                raise TypeError("`signals` must be real-valued (got complex dtype).")
            sig_list = [raw_arr.astype(np.float64, copy=False)]
        else:
            if len(signals) != n_tx:
                raise ValueError(
                    f"Expected {n_tx} source signal(s), got {len(signals)}."
                )
            sig_list = []
            for idx, s in enumerate(signals):
                if s is None:
                    sig_list.append(None)
                    continue
                raw_s = np.asarray(s)
                if np.iscomplexobj(raw_s):
                    raise TypeError(
                        f"signals[{idx}] must be real-valued (got complex dtype)."
                    )
                arr = raw_s.astype(np.float64, copy=False)
                if arr.ndim != 1:
                    raise ValueError(
                        f"signals[{idx}] must be 1D (got shape {arr.shape})."
                    )
                sig_list.append(arr)
    else:
        raise TypeError(
            "signals must be a 1D/2D numpy array or a sequence of 1D arrays."
        )

    if delays is None:
        delay_sec = [0.0] * n_tx
    elif isinstance(delays, np.ndarray) and delays.ndim == 0:
        if delays.dtype == np.bool_ or np.iscomplexobj(delays):
            raise TypeError("`delays` must be real numbers (got bool or complex).")
        if n_tx != 1:
            raise ValueError(
                f"Scalar delay provided, but DynamicResult has {n_tx} source channels."
            )
        delay_sec = [float(delays.item())]
    elif isinstance(delays, (int, float, np.number)) and not isinstance(
        delays, (bool, np.bool_, complex, np.complexfloating)
    ):
        if n_tx != 1:
            raise ValueError(
                f"Scalar delay provided, but DynamicResult has {n_tx} source channels."
            )
        delay_sec = [float(delays)]
    elif isinstance(delays, np.ndarray):
        if delays.ndim != 1:
            raise ValueError(f"`delays` array must be 1D (got shape {delays.shape}).")
        if delays.dtype == np.bool_ or np.iscomplexobj(delays):
            raise TypeError("`delays` must contain real numbers (got bool or complex).")
        if delays.shape[0] != n_tx:
            raise ValueError(f"Expected {n_tx} delay value(s), got {delays.shape[0]}.")
        delay_sec = [float(d) for d in delays]
    elif isinstance(delays, Sequence) and not isinstance(
        delays, (str, bytes, bytearray, memoryview)
    ):
        if len(delays) != n_tx:
            raise ValueError(f"Expected {n_tx} delay value(s), got {len(delays)}.")
        delay_sec = []
        for idx, d in enumerate(delays):
            if isinstance(
                d, (bool, np.bool_, complex, np.complexfloating)
            ) or not isinstance(d, (int, float, np.number)):
                raise TypeError(
                    f"delays[{idx}] must be a real number (got {type(d).__name__})."
                )
            delay_sec.append(float(d))
    else:
        raise TypeError("delays must be None, a scalar float, or a sequence of floats.")

    delay_samples: List[int] = []
    max_active_samples = 0
    max_allowed_samples = int(math.ceil(duration * fs)) + 1

    for idx, (sig, d_sec) in enumerate(zip(sig_list, delay_sec)):
        if not math.isfinite(d_sec) or d_sec < 0.0:
            raise ValueError(f"delays[{idx}] must be finite and >= 0 (got {d_sec}).")
        d_samp = int(math.floor(d_sec * fs))
        delay_samples.append(d_samp)
        if sig is None or sig.shape[0] == 0:
            sig_list[idx] = None
            continue
        if not np.all(np.isfinite(sig)):
            raise ValueError(f"signals[{idx}] contains non-finite values.")
        end_samp = d_samp + sig.shape[0]
        if end_samp > max_allowed_samples:
            raise ValueError(
                f"Source channel {idx} signal + onset delay ({end_samp / fs:.4f} s) "
                f"exceeds DynamicResult.duration ({duration:.4f} s)."
            )
        if end_samp > max_active_samples:
            max_active_samples = end_samp

    return sig_list, delay_samples, max_active_samples


def _iter_vdl_filter_chunks(
    sig: np.ndarray, pair: _DynamicISMPair, chunk_size: int = 16
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Yield bounded ``(sig_bank, local_filter_idx, eff_delays, gains, path_indices)``
    chunks for VDL rendering, unifying flat-gain, small-filter-bank, and
    chunked multiband/air-absorption scenes into a single rendering loop.
    """
    n_paths = pair.delays_samples.shape[0]
    if pair.path_filters is None:
        yield (
            sig[None, :],
            pair.filter_indices,
            pair.delays_samples,
            pair.gains,
            np.arange(n_paths, dtype=np.int32),
        )
        return

    n_filt, f_len = pair.path_filters.shape
    trim = float(pair.filter_trim_offset)
    filt_len = sig.shape[0] + f_len - 1

    for f0 in range(0, n_filt, chunk_size):
        f1 = min(f0 + chunk_size, n_filt)
        p_idx = np.flatnonzero((pair.filter_indices >= f0) & (pair.filter_indices < f1))
        if p_idx.size == 0:
            continue

        # Convolve only the filters actually referenced by active paths in this chunk.
        used_filters, local_idx = np.unique(
            pair.filter_indices[p_idx], return_inverse=True
        )
        sig_bank = np.empty((used_filters.shape[0], filt_len), dtype=np.float64)
        for loc_f, f_idx in enumerate(used_filters):
            sig_bank[loc_f] = fftconvolve(sig, pair.path_filters[int(f_idx)])

        sub_del = pair.delays_samples[p_idx]
        if trim != 0.0:
            sub_del = sub_del - trim
        yield (
            sig_bank,
            np.ascontiguousarray(local_idx, dtype=np.int32),
            np.ascontiguousarray(sub_del, dtype=np.float64),
            np.ascontiguousarray(pair.gains[p_idx], dtype=np.float64),
            p_idx.astype(np.int32, copy=False),
        )


class DynamicResult:
    """
    Signal-independent result of a dynamic (moving source / moving receiver)
    acoustic simulation, returned by :py:meth:`Simulator.compute_dynamic`.

    Stores precomputed control-rate path delays, gains, wall/air-absorption
    filters, optional minimum-phase ``MeasuredDirectivity`` tracks, and
    optional coarse-anchor late diffuse RT RIRs. Any set of dry source signals
    can be rendered through this dynamic scene via :py:meth:`convolve` and
    :py:meth:`render` without recomputing geometry or visibility.
    """

    def __init__(
        self,
        *,
        fs: Union[int, float],
        duration: float,
        control_times: np.ndarray,
        hop_samples: float,
        dynamic_config: DynamicConfig,
        ism_pairs: List[List[_DynamicISMPair]],
        mic_channel_counts: Tuple[int, ...],
        source_channel_counts: Tuple[int, ...],
        speed_of_sound: float,
        hpf_sos: Optional[np.ndarray],
        static_mic_positions: Optional[np.ndarray],
        has_directional_mics: bool,
        has_moving_mics: bool,
        num_threads: int,
        rt_data: Optional[_DynamicRTData] = None,
        hoa_rt_data: Optional[_DynamicHOARTData] = None,
    ):
        self._fs: Union[int, float] = fs
        self._duration: float = float(duration)
        self._control_times: np.ndarray = np.array(
            control_times, dtype=np.float64, order="C", copy=True
        )
        self._control_times.setflags(write=False)
        self._hop_samples: float = float(hop_samples)
        self._dynamic_config: DynamicConfig = dynamic_config
        self._ism_pairs: List[List[_DynamicISMPair]] = ism_pairs
        n_rx = len(ism_pairs)
        n_tx = len(ism_pairs[0]) if n_rx > 0 else 0
        self._mic_channel_counts = _validate_channel_counts(
            "mic_channel_counts", mic_channel_counts, n_rx
        )
        self._source_channel_counts = _validate_channel_counts(
            "source_channel_counts", source_channel_counts, n_tx
        )
        self._speed_of_sound: float = float(speed_of_sound)
        self._hpf_sos: Optional[np.ndarray] = (
            None if hpf_sos is None else np.ascontiguousarray(hpf_sos, dtype=np.float64)
        )
        self._static_mic_positions: Optional[np.ndarray] = (
            None
            if static_mic_positions is None
            else np.array(static_mic_positions, dtype=np.float64, order="C", copy=True)
        )
        if self._static_mic_positions is not None:
            self._static_mic_positions.setflags(write=False)
        self._has_directional_mics: bool = bool(has_directional_mics)
        self._has_moving_mics: bool = bool(has_moving_mics)
        self._num_threads: int = max(1, int(num_threads))
        self._rt_data: Optional[_DynamicRTData] = rt_data
        self._hoa_rt_data: Optional[_DynamicHOARTData] = hoa_rt_data

    @property
    def fs(self) -> Union[int, float]:
        """Sampling frequency in Hz."""
        return self._fs

    @property
    def duration(self) -> float:
        """Active trajectory duration in seconds."""
        return self._duration

    @property
    def control_times(self) -> np.ndarray:
        """Control-rate timestamps ``(n_frames,)`` in seconds."""
        return self._control_times

    @property
    def dynamic_config(self) -> DynamicConfig:
        """Dynamic simulation configuration used to compute this result."""
        return self._dynamic_config

    @property
    def n_mics(self) -> int:
        """Total number of receiver channels."""
        return len(self._ism_pairs)

    @property
    def n_sources(self) -> int:
        """Total number of source channels."""
        return len(self._ism_pairs[0]) if self._ism_pairs else 0

    @property
    def mic_channel_counts(self) -> Tuple[int, ...]:
        """Number of co-located channels for each input :py:class:`Microphone`."""
        return self._mic_channel_counts

    @property
    def source_channel_counts(self) -> Tuple[int, ...]:
        """Number of co-located channels for each input :py:class:`Source`."""
        return self._source_channel_counts

    @property
    def speed_of_sound(self) -> float:
        """Speed of sound in m/s."""
        return self._speed_of_sound

    @property
    def mic_positions(self) -> Optional[np.ndarray]:
        """Read-only ``(n_mics, 3)`` static microphone positions, or ``None`` if moving."""
        return self._static_mic_positions

    @property
    def has_directional_mics(self) -> bool:
        """Whether any receiver channel has a non-omnidirectional directivity."""
        return self._has_directional_mics

    @property
    def rt_anchor_times(self) -> Optional[np.ndarray]:
        """Read-only 1D array of coarse RT anchor timestamps in seconds, or ``None`` if RT is disabled."""
        if self._hoa_rt_data is not None:
            return self._hoa_rt_data.anchor_times
        return None if self._rt_data is None else self._rt_data.anchor_times

    def mic_channel_slice(self, mic_idx: int) -> slice:
        """Return the channel slice in output arrays for input microphone ``mic_idx``."""
        return _channel_slice(self._mic_channel_counts, mic_idx, "mic_idx")

    def source_channel_slice(self, source_idx: int) -> slice:
        """Return the channel slice in output arrays for input source ``source_idx``."""
        return _channel_slice(self._source_channel_counts, source_idx, "source_idx")

    def _compute_output_length(self, max_active_samples: int) -> int:
        if max_active_samples <= 0:
            return 0
        max_delay = 0.0
        max_filter_tail = 0
        has_ism_paths = False
        for row in self._ism_pairs:
            for pair in row:
                if pair.delays_samples.shape[0] == 0:
                    continue
                has_ism_paths = True
                if pair.max_delay_samples > max_delay:
                    max_delay = pair.max_delay_samples
                path_tail = (
                    max(0, pair.path_filters.shape[1] - 1 - pair.filter_trim_offset)
                    if pair.path_filters is not None
                    else 0
                )
                if pair.mic_ir_track is not None:
                    path_tail += max(0, pair.mic_ir_track.h_min_table.shape[1] - 1)
                if pair.src_ir_track is not None:
                    path_tail += max(0, pair.src_ir_track.h_min_table.shape[1] - 1)
                if path_tail > max_filter_tail:
                    max_filter_tail = path_tail
        vdl_margin = self._dynamic_config.vdl_taps // 2 + 2 if has_ism_paths else 0
        n_ism = int(
            max_active_samples + math.ceil(max_delay) + max_filter_tail + vdl_margin
        )
        n_rt = 0
        if self._rt_data is not None and self._rt_data.anchor_rirs:
            max_rt_len = max(r.shape[2] for r in self._rt_data.anchor_rirs)
            if max_rt_len > 0:
                n_rt = int(max_active_samples + max_rt_len - 1)
        elif self._hoa_rt_data is not None and self._hoa_rt_data.anchor_hoa_rirs:
            max_rt_len = max(
                (
                    r.shape[2]
                    for mic_anchors in self._hoa_rt_data.anchor_hoa_rirs
                    for r in mic_anchors
                ),
                default=0,
            )
            max_dec_tail = max(
                (
                    max(0, d.filter_length - 1 - d.modeling_delay)
                    for d in self._hoa_rt_data.decoders
                ),
                default=0,
            )
            if max_rt_len > 0:
                n_rt = int(max_active_samples + max_rt_len - 1 + max_dec_tail)
        return max(n_ism, n_rt)

    def convolve(
        self,
        signals,
        *,
        delays=None,
        num_threads: Optional[int] = None,
    ) -> np.ndarray:
        """
        Render per-source microphone signals (premix) through the time-varying
        acoustic propagation engine.

        Parameters
        ----------
        signals : ndarray or sequence of 1D ndarrays
            Dry source waveforms (one 1D array per source channel).
        delays : float or sequence of float, optional
            Per-source onset delays in seconds (default: ``0.0``).
        num_threads : int, optional
            Override worker thread count for VDL rendering.

        Returns
        -------
        premix : ndarray, shape ``(n_sources, n_mics, n_samples)``, dtype float64
            Time-varying microphone signals for each ``(source_ch, mic_ch)`` pair,
            matching :py:meth:`RIRResult.convolve`.
        """
        n_rx = self.n_mics
        n_tx = self.n_sources
        n_threads = _validate_num_threads(num_threads, self._num_threads)
        sig_list, delay_samples, max_active = _normalize_render_signals(
            signals, n_tx, delays, float(self._fs), self._duration
        )
        n_out = self._compute_output_length(max_active)
        if n_out == 0:
            return np.zeros((n_tx, n_rx, 0), dtype=np.float64)

        padded_sigs: List[Optional[np.ndarray]] = []
        for sig, d_samp in zip(sig_list, delay_samples):
            if sig is None:
                padded_sigs.append(None)
            elif d_samp == 0:
                padded_sigs.append(np.ascontiguousarray(sig, dtype=np.float64))
            else:
                buf = np.zeros(d_samp + sig.shape[0], dtype=np.float64)
                buf[d_samp:] = sig
                padded_sigs.append(buf)

        premix = np.zeros((n_tx, n_rx, n_out), dtype=np.float64)
        pairs = [(rx, tx) for rx in range(n_rx) for tx in range(n_tx)]
        n_pairs = len(pairs)
        pair_workers = min(n_threads, n_pairs) if (n_threads > 1 and n_pairs > 1) else 1
        inner_threads = (
            max(1, n_threads // pair_workers) if pair_workers > 1 else n_threads
        )
        vdl_taps = self._dynamic_config.vdl_taps
        lut_phases = self._dynamic_config.vdl_lut_phases

        def _render_pair(pair_idx: int):
            rx, tx = pairs[pair_idx]
            pair = self._ism_pairs[rx][tx]
            sig = padded_sigs[tx]
            if sig is None or sig.size == 0:
                return

            out_buf = premix[tx, rx]
            if pair.delays_samples.shape[0] > 0:
                has_ir_dir = (
                    pair.mic_ir_track is not None or pair.src_ir_track is not None
                )
                if not has_ir_dir:
                    for sig_bank, f_idx, del_c, gain_c, _ in _iter_vdl_filter_chunks(
                        sig, pair
                    ):
                        libroom.vdl_render(
                            sig_bank,
                            f_idx,
                            del_c,
                            gain_c,
                            self._hop_samples,
                            out_buf,
                            vdl_taps,
                            lut_phases,
                            inner_threads,
                        )
                else:
                    x_p = np.empty(n_out, dtype=np.float64)
                    zero_idx = np.zeros(1, dtype=np.int32)
                    for (
                        sig_bank,
                        f_idx,
                        del_c,
                        gain_c,
                        p_idx,
                    ) in _iter_vdl_filter_chunks(sig, pair):
                        for k in range(p_idx.shape[0]):
                            if not np.any(gain_c[k] != 0.0):
                                continue
                            x_p.fill(0.0)
                            libroom.vdl_render(
                                sig_bank[int(f_idx[k]) : int(f_idx[k]) + 1],
                                zero_idx,
                                del_c[k : k + 1],
                                gain_c[k : k + 1],
                                self._hop_samples,
                                x_p,
                                vdl_taps,
                                lut_phases,
                                inner_threads,
                            )
                            if np.any(x_p != 0.0):
                                _apply_time_varying_minphase_ir(
                                    x_p,
                                    int(p_idx[k]),
                                    pair.mic_ir_track,
                                    pair.src_ir_track,
                                    self._hop_samples,
                                    out_buf,
                                )

            if self._rt_data is not None:
                _render_rt_anchors(sig, rx, tx, self._rt_data, float(self._fs), out_buf)

            if self._hoa_rt_data is None:
                filtered = _apply_zero_phase_hpf(out_buf, self._hpf_sos)
                if filtered is not out_buf:
                    premix[tx, rx] = filtered

        if pair_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=pair_workers
            ) as pool:
                list(pool.map(_render_pair, range(n_pairs)))
        else:
            for p_idx in range(n_pairs):
                _render_pair(p_idx)

        if self._hoa_rt_data is not None:
            hoa_data = self._hoa_rt_data
            n_mic_objs = len(hoa_data.mic_rx_slices)
            hoa_jobs = [
                (m_idx, tx)
                for m_idx in range(n_mic_objs)
                for tx in range(n_tx)
                if padded_sigs[tx] is not None and padded_sigs[tx].size > 0
            ]

            def _run_hoa_job(job: Tuple[int, int]):
                m_idx, tx = job
                sig = padded_sigs[tx]
                assert sig is not None
                _render_hoa_rt_for_mic_tx(
                    sig,
                    m_idx,
                    tx,
                    hoa_data,
                    float(self._fs),
                    self._hop_samples,
                    premix[tx],
                )

            hoa_workers = (
                min(n_threads, len(hoa_jobs))
                if (n_threads > 1 and len(hoa_jobs) > 1)
                else 1
            )
            if hoa_workers > 1:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=hoa_workers
                ) as pool:
                    list(pool.map(_run_hoa_job, hoa_jobs))
            else:
                for job in hoa_jobs:
                    _run_hoa_job(job)

            if self._hpf_sos is not None:
                for rx, tx in pairs:
                    sig = padded_sigs[tx]
                    if sig is None or sig.size == 0:
                        continue
                    filtered = _apply_zero_phase_hpf(premix[tx, rx], self._hpf_sos)
                    if filtered is not premix[tx, rx]:
                        premix[tx, rx] = filtered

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
        acoustic context (``fs``, ``speed_of_sound``, ``has_directional_mics``,
        and static ``mic_positions`` when microphones are stationary).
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
            if self._has_moving_mics and isinstance(noz, DiffuseNoise):
                raise NotImplementedError(
                    "DiffuseNoise requires static microphone positions and is not "
                    "supported with moving microphones."
                )
            total += noz.generate(
                mix_arr,
                mic_positions=self._static_mic_positions,
                fs=float(self._fs),
                speed_of_sound=self._speed_of_sound,
                has_directional_mics=self._has_directional_mics,
                seed=rng,
            )
        return total

    def add_noise(
        self,
        clean_mix: np.ndarray,
        noise: Optional[NoiseInput],
        *,
        seed: SeedLike = None,
        return_noise: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Add background noise to a clean microphone mix."""
        return _add_noise_impl(
            self, clean_mix, noise, seed=seed, return_noise=return_noise
        )

    def render(
        self,
        signals,
        *,
        delays=None,
        noise: Optional[NoiseInput] = None,
        seed: SeedLike = None,
        return_details: bool = False,
        num_threads: Optional[int] = None,
    ) -> Union[np.ndarray, RenderResult]:
        """
        Render dynamic microphone signals by streaming ``signals`` through the
        time-varying acoustic propagation engine, summing across sources, and
        optionally adding background noise.
        """
        noises = _normalize_noises(noise)
        premix = self.convolve(signals, delays=delays, num_threads=num_threads)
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
                mix=mix, clean_mix=clean_mix, premix=premix, noise=noise_arr
            )
        return mix


def build_dynamic_ism_scene(
    *,
    geometry: RoomGeometry,
    cpp_geometry: Optional[libroom.Geometry],
    fs: Union[int, float],
    c: float,
    n_bands: int,
    octave_bands,
    air_abs_coeffs: Optional[np.ndarray],
    min_phase: bool,
    max_order: Optional[int],
    is_hybrid: bool,
    hpf_sos: Optional[np.ndarray],
    sources: Tuple[Source, ...],
    mics: Tuple[Microphone, ...],
    duration: float,
    dynamic_config: DynamicConfig,
    num_threads: int,
    rt_anchor_synth_fn=None,
    hoa_rt_synth_fn=None,
) -> DynamicResult:
    """
    Precompute dynamic ISM path tracks (including spherical min-phase + ITD
    ``MeasuredDirectivity`` tracks) and optional coarse-anchor RT RIRs for all
    ``(rx_ch, tx_ch)`` channel pairs.
    """
    _validate_dynamic_directivities(sources, mics, fs)

    is_anechoic = isinstance(geometry, AnechoicGeometry)
    is_shoebox = isinstance(geometry, ShoeBoxGeometry)
    grid = _build_control_grid(
        geometry,
        cpp_geometry,
        sources,
        mics,
        fs,
        c,
        max_order,
        duration,
        dynamic_config,
    )
    _validate_moving_sources(
        sources, grid.t_check, duration, c, is_anechoic, cpp_geometry
    )

    tx_parent = [s_idx for s_idx, s in enumerate(sources) for _ in s.directivities]
    tx_dirs: List[Optional[Directivity]] = [d for s in sources for d in s.directivities]
    source_channel_counts = tuple(s.n_channels for s in sources)

    rx_parent = [m_idx for m_idx, m in enumerate(mics) for _ in m.directivities]
    rx_dirs: List[Optional[Directivity]] = [d for m in mics for d in m.directivities]
    mic_channel_counts = tuple(m.n_channels for m in mics)

    n_rx, n_tx = len(rx_dirs), len(tx_dirs)
    mic_pos_by_obj = [
        _eval_pos_clamped(m, grid.t_active, max_time=duration) for m in mics
    ]
    mic_rot_by_obj = [
        _eval_rot_clamped(m, grid.t_active, max_time=duration) for m in mics
    ]
    mic_inside_by_obj: List[Optional[np.ndarray]] = []
    if is_anechoic:
        mic_inside_by_obj = [None] * len(mics)
    else:
        assert cpp_geometry is not None
        for m_pos in mic_pos_by_obj:
            pts_f32 = np.ascontiguousarray(
                m_pos[: grid.n_unique_active], dtype=np.float32
            )
            inside = np.empty(grid.n_frames, dtype=bool)
            for j in range(grid.n_unique_active):
                inside[j] = cpp_geometry.contains(pts_f32[j], True)
            if grid.n_unique_active < grid.n_frames:
                inside[grid.n_unique_active :] = inside[grid.n_unique_active - 1]
            mic_inside_by_obj.append(inside)

    if max_order is None:
        ism_pairs = [
            [_DynamicISMPair.empty(grid.n_frames) for _ in range(n_tx)]
            for _ in range(n_rx)
        ]
    else:
        fade_frames = (
            int(round(dynamic_config.visibility_fade_time * dynamic_config.update_rate))
            if dynamic_config.visibility_fade_time > 0.0
            else 0
        )
        finalize_kwargs = dict(
            fs=fs,
            n_bands=n_bands,
            is_anechoic=is_anechoic,
            air_abs_coeffs=air_abs_coeffs,
            octave_bands=octave_bands,
            min_phase=min_phase,
        )

        sb_lattice: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = (
            None
        )
        wall_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        if is_anechoic:
            sb_lattice = (
                np.eye(3, dtype=np.float64)[None, :, :],
                np.zeros((1, 3), dtype=np.float64),
                np.ones((1, 1), dtype=np.float64),
                np.full((1, 3), -1.0, dtype=np.float64),
            )
        elif is_shoebox:
            assert cpp_geometry is not None
            cpp_walls = cpp_geometry.walls
            wall_trans = np.column_stack(
                [
                    np.sqrt(
                        np.maximum(
                            0.0, 1.0 - np.asarray(w.absorption, dtype=np.float64)
                        )
                    )
                    for w in cpp_walls
                ]
            )
            wall_scat = np.column_stack(
                [np.asarray(w.scatter, dtype=np.float64) for w in cpp_walls]
            )
            sb_lattice = _shoebox_lattice_paths(
                np.asarray(cpp_geometry.shoebox_size, dtype=np.float64),
                wall_trans,
                wall_scat,
                max_order,
                is_hybrid,
            )
        else:
            assert cpp_geometry is not None
            cpp_walls = cpp_geometry.walls
            wall_arrays = (
                np.stack(
                    [np.asarray(w.origin, dtype=np.float64) for w in cpp_walls], axis=0
                ),
                np.stack(
                    [np.asarray(w.normal, dtype=np.float64) for w in cpp_walls], axis=0
                ),
                np.stack(
                    [
                        np.sqrt(
                            np.maximum(
                                0.0, 1.0 - np.asarray(w.absorption, dtype=np.float64)
                            )
                        )
                        * (
                            np.sqrt(
                                np.maximum(
                                    0.0, 1.0 - np.asarray(w.scatter, dtype=np.float64)
                                )
                            )
                            if is_hybrid
                            else 1.0
                        )
                        for w in cpp_walls
                    ],
                    axis=0,
                ),
            )

        geom_cache: Dict[Tuple[int, int], _PairGeometry] = {}
        for m_idx, mic in enumerate(mics):
            for s_idx, src in enumerate(sources):
                if sb_lattice is not None:
                    geom_cache[(m_idx, s_idx)] = _trace_pair_shoebox_or_anechoic(
                        src=src,
                        mic_pos=mic_pos_by_obj[m_idx],
                        mic_inside=mic_inside_by_obj[m_idx],
                        sb_lattice=sb_lattice,
                        grid=grid,
                        c=c,
                        retarded_iters=dynamic_config.retarded_time_iters,
                        fade_frames=fade_frames,
                        duration=duration,
                        finalize_kwargs=finalize_kwargs,
                    )
                else:
                    assert cpp_geometry is not None and wall_arrays is not None
                    geom_cache[(m_idx, s_idx)] = _trace_pair_general(
                        cpp_geometry=cpp_geometry,
                        src=src,
                        mic=mic,
                        mic_pos=mic_pos_by_obj[m_idx],
                        mic_inside=mic_inside_by_obj[m_idx],
                        wall_arrays=wall_arrays,
                        grid=grid,
                        c=c,
                        max_order=max_order,
                        is_hybrid=is_hybrid,
                        retarded_iters=dynamic_config.retarded_time_iters,
                        fade_frames=fade_frames,
                        num_threads=num_threads,
                        duration=duration,
                        finalize_kwargs=finalize_kwargs,
                    )

        ism_pairs = [
            [
                _assemble_ism_pair(
                    geom_cache[(rx_parent[rx], tx_parent[tx])],
                    rx_dirs[rx],
                    mic_rot_by_obj[rx_parent[rx]],
                    tx_dirs[tx],
                )
                for tx in range(n_tx)
            ]
            for rx in range(n_rx)
        ]

    rt_data: Optional[_DynamicRTData] = None
    hoa_rt_data: Optional[_DynamicHOARTData] = None
    if dynamic_config.rt_hoa_order is not None and hoa_rt_synth_fn is not None:
        anchor_times = select_rt_anchor_times(
            sources,
            mics,
            grid.t_check,
            duration,
            dynamic_config.rt_max_dist,
            dynamic_config.rt_max_angle,
            ignore_mic_rotation=True,
        )
        hoa_rt_data = hoa_rt_synth_fn(
            anchor_times, mic_rot_by_obj, dynamic_config.rt_hoa_order
        )
    elif rt_anchor_synth_fn is not None:
        anchor_times = select_rt_anchor_times(
            sources,
            mics,
            grid.t_check,
            duration,
            dynamic_config.rt_max_dist,
            dynamic_config.rt_max_angle,
        )
        rt_data = _DynamicRTData(
            anchor_times=anchor_times, anchor_rirs=rt_anchor_synth_fn(anchor_times)
        )

    has_moving_mics = any(m.is_moving for m in mics)
    static_mic_positions = (
        None
        if has_moving_mics
        else np.stack(
            [
                np.asarray(mics[rx_parent[rx]].position, dtype=np.float64)
                for rx in range(n_rx)
            ],
            axis=0,
        )
    )
    has_dir_mics = any(_is_directional_directivity(d) for d in rx_dirs)

    return DynamicResult(
        fs=fs,
        duration=duration,
        control_times=grid.t_ctrl,
        hop_samples=grid.hop_samples,
        dynamic_config=dynamic_config,
        ism_pairs=ism_pairs,
        mic_channel_counts=mic_channel_counts,
        source_channel_counts=source_channel_counts,
        speed_of_sound=c,
        hpf_sos=hpf_sos,
        static_mic_positions=static_mic_positions,
        has_directional_mics=has_dir_mics,
        has_moving_mics=has_moving_mics,
        num_threads=num_threads,
        rt_data=rt_data,
        hoa_rt_data=hoa_rt_data,
    )


__all__ = [
    "DynamicResult",
    "_DynamicHOARTData",
    "_DynamicIRTrack",
    "_DynamicISMPair",
    "_DynamicRTData",
    "_RotatedDirectivity",
    "_eval_pos_clamped",
    "_eval_rot_clamped",
    "build_dynamic_ism_scene",
    "rotate_directivity_for_anchor",
    "select_rt_anchor_times",
]
