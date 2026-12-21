# Some classes to apply rotate objects or indicate directions in 3D space.
# Copyright (C) 2024  Robin Scheibler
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
r"""
Internal routines used for simulation using the ray tracing method.
In particular, how to transform the histograms obtained from the core
simulation engine into impulse responses.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from .. import libroom, random
from ..parameters import constants


@dataclass(frozen=True)
class MarginalRTHistogram:
    """Pre-reduced C++ RT marginal histograms ``(n_bands, n_bins)`` and ``(n_dirs, n_bins)``."""

    band_hist: np.ndarray
    dir_hist: np.ndarray


def poisson_sequence(volume, duration, c, max_rate=10000, t0=None, rng=None):
    """
    Generate an inhomogeneous Poisson pulse sequence with rate
    ``lambda(t) = min(4 * pi * c**3 / volume * t**2, max_rate)`` on
    ``[t0, t0 + duration]`` using exact Lewis-Shedler thinning [1]_.

    Parameters
    ----------
    volume: float
        Volume of the room in m^3.
    duration: float
        Duration of the sequence after ``t0`` in seconds.
    c: float
        Speed of sound in m/s.
    max_rate: float, optional
        Maximum (saturation) pulse rate in pulses per second (default: 10000).
    t0: float, optional
        Start time of the sequence in seconds. If ``None``, defaults to the
        mean time of the first reflection ``(2 * ln(2) / fpcv)**(1/3)``.
    rng: numpy.random.Generator, optional
        Random number generator. Defaults to the package-wide RNG when ``None``.

    Returns
    -------
    t0: float
        Start time of the sequence.
    times: numpy.ndarray
        Arrival times starting at ``t0`` and ending at the first accepted
        arrival ``>= t0 + duration``.

    References
    ----------
    .. [1] P. A. W. Lewis and G. S. Shedler, *Simulation of nonhomogeneous
           Poisson processes by thinning,* Naval Research Logistics Quarterly,
           vol. 26, no. 3, pp. 403-413, 1979.
    """
    # Get the random number generator.
    if rng is None:
        rng = random.get_rng()

    # repeated constant: 4 * pi * c^3 / V
    fpcv = 4.0 * math.pi * (c**3) / volume

    if t0 is None:
        # initial time
        t0 = ((2.0 * math.log(2.0)) / fpcv) ** (1.0 / 3.0)
    t0 = float(t0)
    t_end = t0 + float(duration)
    if t_end <= t0:
        return t0, np.array([t0], dtype=np.float64)

    # Exact Lewis-Shedler (1979) thinning:
    # Draw candidate arrivals from a homogeneous Poisson process at `max_rate`
    # and accept each candidate t with probability min(fpcv * t^2, max_rate) / max_rate.
    # For t >= t_sat, the acceptance probability is identically 1.
    t_sat = math.sqrt(max_rate / fpcv)
    scale = 1.0 / max_rate

    chunks = [np.array([t0], dtype=np.float64)]
    t_cand = t0
    t_last_accepted = t0

    while t_last_accepted < t_end:
        rem = max(t_end - t_cand, 0.0)
        batch = max(64, int(rem * max_rate * 1.15) + 64)
        dts = rng.exponential(scale, size=batch)
        ts = t_cand + np.cumsum(dts)
        t_cand = float(ts[-1])

        if ts[0] < t_sat:
            sat_idx = int(np.searchsorted(ts, t_sat, side="left"))
            if sat_idx > 0:
                ts_inhom = ts[:sat_idx]
                keep = rng.random(size=sat_idx) * max_rate <= fpcv * (
                    ts_inhom * ts_inhom
                )
                accepted = (
                    ts_inhom[keep]
                    if sat_idx == batch
                    else np.concatenate((ts_inhom[keep], ts[sat_idx:]))
                )
            else:
                accepted = ts
        else:
            accepted = ts

        if accepted.size == 0:
            continue

        if accepted[-1] >= t_end:
            stop = int(np.searchsorted(accepted, t_end, side="left")) + 1
            chunks.append(accepted[:stop])
            break

        chunks.append(accepted)
        t_last_accepted = float(accepted[-1])
    return t0, np.concatenate(chunks)


def binary_sequence(times, fs, rng=None):
    # Get the random number generator.
    if rng is None:
        rng = random.get_rng()

    indices = (times * fs).astype(np.int64)
    seq = np.zeros(int(np.max(indices)) + 1)
    seq[indices] = rng.choice([1, -1], size=len(indices))

    return seq


def _sample_directional_draws(times, hist, hist_bin_size, fs, rng):
    """
    Draw shared stochastic Poisson arrival scales and DOA indices for one
    co-located receiver group using C++ per-bin CDF binary search
    (``libroom.sample_directional_cdf``).
    """
    indices = (times * fs).astype(np.int64)
    # Count total arrivals per integer sample (preserving duplicate collisions
    # so expected energy per bin is exact at every sampling rate).
    counts = np.bincount(indices).astype(np.float64)
    hbss_local = max(1, int(round(hist_bin_size * fs)))
    win = np.ones(2 * hbss_local, dtype=np.float64) / 2.0
    seq_power = fftconvolve(counts, win, mode="same")
    nonzero = seq_power > 1e-10
    seq_power_norm = np.where(nonzero, 1.0 / np.where(nonzero, seq_power, 1.0), 0.0)

    n_dirs = hist.shape[0]

    if n_dirs == 1:
        r_ind = None
    else:
        n_bins_h = hist.shape[-1]
        # Histograms are indexed by absolute arrival time from t = 0.
        bins = np.floor(times / hist_bin_size).astype(np.int64)
        bins = np.clip(bins, 0, n_bins_h - 1)
        z = rng.uniform(size=bins.shape[0])
        r_ind = libroom.sample_directional_cdf(hist, bins, z)

    signs = 2.0 * rng.integers(0, 2, size=len(indices)) - 1.0
    scale = signs * np.sqrt(seq_power_norm[indices])
    return indices, scale, r_ind


def _synthesize_directional_sequence(indices, scale, r_ind, response, n_threads):
    """Apply a single channel's directional response to shared stochastic draws."""
    resp = np.ascontiguousarray(response, dtype=np.float64)
    n_taps = resp.shape[1]
    max_idx = int(np.max(indices))
    seq = np.zeros(max_idx + n_taps + 1, dtype=np.float64)
    r_arr = (
        np.empty(0, dtype=np.int32)
        if r_ind is None
        else np.ascontiguousarray(r_ind, dtype=np.int32)
    )
    libroom.directional_delay_sum(
        resp,
        r_arr,
        np.ascontiguousarray(indices, dtype=np.int32),
        np.ascontiguousarray(scale, dtype=np.float64),
        seq,
        n_threads,
    )
    return seq


def directional_sequence(
    t0, times, response, hist, hist_bin_size, fs, rng=None, num_threads=None
):
    """
    This method construct a sequence of delta, possibly convolved with directional
    impulse response according to the directional energy distribution given by ``hist``.
    In addition, the sequence is locally scaled to have unit energy per histogram bin.

    Parameters
    ----------
    t0: float
        Unused (retained for backwards compatibility; ``hist`` is indexed by
        absolute arrival time from ``t = 0``).
    times: (n_deltas,)
        The time of the deltas in the sequence.
    response: (n_dirs, n_taps)
        The directional response of the receiver.
    hist: (n_dirs, n_bins)
        The histograms of direction of arrival probability.
    hist_bin_size: float
        The length in seconds of a bin of the histogram.
    fs: float
        The sampling frequency of the sequence.

    Returns
    -------
    ndarray
        A sequence built according to D. Schroeder, "Physically based real-time
        auralization of interactive virtual environments," Section 5.3.4, "Binaural
        Room Impulse Response".
    """
    if rng is None:
        rng = random.get_rng()
    raw_threads = constants.get("num_threads") if num_threads is None else num_threads
    n_threads = max(1, int(raw_threads or 1))

    indices, scale, r_ind = _sample_directional_draws(
        times, hist, hist_bin_size, fs, rng
    )
    return _synthesize_directional_sequence(indices, scale, r_ind, response, n_threads)


def interp_hist(hist, N):
    """
    interpolate the histogram on N samples

    we use the  bin centers as anchors
    since we can't interpolate outside the anchors, we just repeat
    the first and last value to fill the array

    Parameters
    ----------
    hist: ndarray, (..., bins)
        The histogram to interpolate.
    N: int
        The number samples.
    """
    if N == 0:
        return np.empty((*hist.shape[:-1], 0), dtype=np.float64)

    n_input = hist.shape[-1]
    if n_input == 1:
        return np.broadcast_to(
            np.asarray(hist, dtype=np.float64), (*hist.shape[:-1], N)
        ).copy()

    hbss = N // n_input
    pad = hbss // 2
    end = N - pad
    span = N - 1 - 2 * pad
    out = np.empty((*hist.shape[:-1], N), dtype=np.float64)

    if span <= 0:
        out[...] = hist[..., [0]]
        return out

    x = np.arange(pad, end, dtype=np.float64)
    pos = (x - pad) * ((n_input - 1) / span)
    idx = np.minimum(pos.astype(np.intp), n_input - 2)
    w = pos - idx
    out[..., pad:end] = (1.0 - w) * hist[..., idx] + w * hist[..., idx + 1]
    if pad > 0:
        out[..., :pad] = out[..., [pad]]
        out[..., end:] = out[..., [end - 1]]
    return out


def seq_rolling_power(seq, hbss, filter_length_mult=1):
    """Smooth local energy of the sequence."""
    filter = np.ones(filter_length_mult * hbss) / filter_length_mult
    return fftconvolve(seq**2, filter, mode="same")


def adjust_length_and_stack(histograms, n_bins):
    def adjust_length(h, n):
        if h.shape[-1] > n:
            return h[..., :n]
        elif h.shape[-1] < n:
            pad_width = [(0, 0)] * (h.ndim - 1) + [(0, n - h.shape[-1])]
            return np.pad(h, pad_width)
        else:
            return h

    return np.stack([adjust_length(h, n_bins) for h in histograms], axis=0)


def _prepare_directional_response(directional_responses, n_dirs, n_bands, octave_bands):
    response = directional_responses["response"]
    if not directional_responses["is_impulse_response"]:
        if response.ndim == 1:
            return np.broadcast_to(response[:, None], (n_dirs, 1))
        if response.ndim == 2 and response.shape[1] == n_bands:
            return octave_bands.synthesis(response)
        raise ValueError(
            f"Invalid response shape {response.shape} found "
            f"with n_bands != {response.shape[-1]}"
        )
    return response


def compute_rt_rirs_group(
    t0,
    histograms,
    directional_responses_list,
    hist_bin_size,
    hist_bin_size_samples,
    volume_room,
    fdl,
    c,
    fs,
    octave_bands,
    air_abs_coeffs=None,
    rng=None,
    num_threads=None,
):
    """
    Synthesize ray-tracing RIRs for a group of ``K`` co-located receiver
    channels sharing one directional energy histogram.

    Poisson reflection arrival times, random signs, and drawn DOA indices are
    shared across all ``K`` channels so co-located receivers (e.g., binaural
    HRTF pairs, stereo coincident pairs, FOA/HOA capsules) preserve physical
    spatial coherence / interaural cross-correlation (IACC) while computing
    histogram stacking, interpolation, and stochastic draws only once.
    """
    n_channels = len(directional_responses_list)
    if n_channels == 0:
        return []

    fdl2 = fdl // 2  # delay due to fractional delay filter
    hbss = int(hist_bin_size_samples)

    if isinstance(histograms, MarginalRTHistogram):
        # Pre-reduced marginal histograms from C++ RTResult:
        # hist_bands: (n_bands, n_bins), hist_directions: (n_dirs, n_bins)
        hist_bands = histograms.band_hist
        hist_directions = histograms.dir_hist
        if hist_bands.ndim != 2 or hist_directions.ndim != 2:
            raise ValueError(
                "MarginalRTHistogram arrays must be 2D "
                f"(got {hist_bands.ndim}D and {hist_directions.ndim}D)."
            )
        if hist_bands.shape[1] != hist_directions.shape[1]:
            raise ValueError(
                "MarginalRTHistogram band_hist and dir_hist must have the same "
                f"number of time bins (got {hist_bands.shape[1]} vs "
                f"{hist_directions.shape[1]})."
            )
        n_bins_raw = int(hist_bands.shape[1])
        if n_bins_raw == 0:
            return [np.zeros(fdl2) for _ in range(n_channels)]

        # Trim trailing all-zero columns if constructed outside C++ RTResult
        col_sums = hist_bands.sum(axis=0)
        if col_sums[-1] == 0:
            nz = np.nonzero(col_sums)[0]
            if len(nz) == 0:
                return [np.zeros(fdl2) for _ in range(n_channels)]
            n_bins_raw = int(nz[-1]) + 1
            hist_bands = hist_bands[:, :n_bins_raw]
            hist_directions = hist_directions[:, :n_bins_raw]

        if math.isclose(hist_bin_size * fs, hbss, rel_tol=1e-12, abs_tol=1e-12):
            n_bins = n_bins_raw
        else:
            t_max = n_bins_raw * hist_bin_size
            n_bins = math.ceil(t_max * fs / hbss)
        N = n_bins * hbss
        if n_bins > n_bins_raw:
            pad_w = ((0, 0), (0, n_bins - n_bins_raw))
            hist_bands = np.pad(hist_bands, pad_w)
            hist_directions = np.asfortranarray(np.pad(hist_directions, pad_w))
        elif n_bins < n_bins_raw:
            hist_bands = hist_bands[:, :n_bins]
            hist_directions = hist_directions[:, :n_bins]
        n_bands = int(hist_bands.shape[0])
        n_dirs = int(hist_directions.shape[0])
    else:
        # Legacy list[ndarray] of per-direction (n_bands, n_bins_d) histograms
        def last_el(x):
            return 0 if len(x) == 0 else x[-1] + 1

        n_bins = max(last_el(np.nonzero(h.sum(axis=0))[0]) for h in histograms)
        if n_bins == 0:
            return [np.zeros(fdl2) for _ in range(n_channels)]

        if not math.isclose(hist_bin_size * fs, hbss, rel_tol=1e-12, abs_tol=1e-12):
            t_max = n_bins * hist_bin_size
            n_bins = math.ceil(t_max * fs / hbss)
        N = n_bins * hbss

        # Consolidate histograms once: shape (directions, bands, bins)
        hist_all = adjust_length_and_stack(histograms, n_bins)
        n_dirs, n_bands, _ = hist_all.shape
        hist_directions = np.sum(hist_all, axis=1)
        hist_bands = np.sum(hist_all, axis=0)

    if rng is None:
        rng = random.get_rng()
    raw_threads = constants.get("num_threads") if num_threads is None else num_threads
    n_threads = max(1, int(raw_threads or 1))

    # Precompute shared band envelope and air absorption once for the group.
    hist_interp_sqrt = np.sqrt(np.maximum(interp_hist(hist_bands, N), 0.0))
    air_abs = None
    if air_abs_coeffs is not None:
        air_abs = np.exp(
            -0.5 * air_abs_coeffs[:, None] * np.arange(N)[None, :] / fs * c
        )

    # Shared stochastic sequence draws for physical inter-channel coherence.
    _, delta_times = poisson_sequence(volume_room, N / fs, c, t0=t0, rng=rng)
    indices, scale, r_ind = _sample_directional_draws(
        delta_times, hist_directions, hist_bin_size, fs, rng
    )

    out_rirs = []
    for dir_resp in directional_responses_list:
        response = _prepare_directional_response(
            dir_resp, n_dirs, n_bands, octave_bands
        )
        seq = _synthesize_directional_sequence(
            indices, scale, r_ind, response, n_threads
        )
        seq = seq[:N]

        if n_bands > 1:
            seq_bands = octave_bands.analysis(seq, workers=n_threads).T
        else:
            seq_bands = seq[None, :]

        rir_bands = seq_bands * hist_interp_sqrt

        if air_abs is not None:
            if rir_bands.shape[0] == 1:
                rir_bands = np.atleast_2d(
                    octave_bands.analysis(rir_bands[0, :], workers=n_threads).T
                )
            rir_bands = rir_bands * air_abs

        out_rirs.append(np.pad(np.sum(rir_bands, axis=0), (fdl2, 0)))

    return out_rirs


def compute_rt_rir(
    t0,
    histograms,
    directional_responses,
    hist_bin_size,
    hist_bin_size_samples,
    volume_room,
    fdl,
    c,
    fs,
    octave_bands,
    air_abs_coeffs=None,
    rng=None,
    num_threads=None,
):
    return compute_rt_rirs_group(
        t0,
        histograms,
        [directional_responses],
        hist_bin_size,
        hist_bin_size_samples,
        volume_room,
        fdl,
        c,
        fs,
        octave_bands,
        air_abs_coeffs=air_abs_coeffs,
        rng=rng,
        num_threads=num_threads,
    )[0]
