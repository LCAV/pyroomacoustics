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

import numpy as np
from scipy.signal import fftconvolve

from .. import libroom, random
from ..parameters import constants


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
    seq = np.zeros(indices[-1] + 1)
    seq[indices] = rng.choice([1, -1], size=len(indices))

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
        Time of the first delta.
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
    A sequence built according to D. Schroeder, "Physically based real-time
    auralization of interactive virtual environments," Section 5.3.4, "Binaural
    Room Impulse Response".
    """
    if rng is None:
        rng = random.get_rng()
    n_threads = constants.get("num_threads") if num_threads is None else num_threads

    # Compute the delta binary sequency first to compute local energy average
    # for each sequence bin.
    seq_bp = binary_sequence(times, fs, rng=rng)
    hbss_local = max(1, int(round(hist_bin_size * fs)))
    seq_power = seq_rolling_power(seq_bp, hbss_local, filter_length_mult=2)
    nonzero = seq_power > 1e-10
    seq_power_norm = np.where(nonzero, 1.0 / np.where(nonzero, seq_power, 1.0), 0.0)

    # Rounded times of the deltas.
    indices = (times * fs).astype(np.int64)
    n_dirs = hist.shape[0]
    n_taps = response.shape[1]

    if n_dirs == 1:
        r_ind = None
    else:
        # Attribute each delta to a histogram bin.
        bins = np.floor((times - t0) / hist_bin_size).astype(np.int64)
        bins = np.clip(bins, 0, hist.shape[-1] - 1)

        # Compute the CDF over directions.
        # When all the bins are zero, we use a uniform distribution.
        cumul_hist = np.cumsum(hist, axis=0)
        cumul_uniform = np.cumsum(np.ones((n_dirs, 1)), axis=0)
        mask = cumul_hist[[-1], :] > 1e-10
        denom = np.where(mask, cumul_hist[[-1], :], cumul_uniform[[-1], :])
        cdf = np.where(mask, cumul_hist, cumul_uniform) / denom

        # CDF of directions for each delta.
        cdf_per_delta = cdf[:, bins]

        # Draw a response at random for each delta.
        z = rng.uniform(size=bins.shape[0])
        r_ind = np.minimum(np.sum(z[None, :] > cdf_per_delta, axis=0), n_dirs - 1)

    signs = 2.0 * rng.integers(0, 2, size=len(indices)) - 1.0
    scale = signs * np.sqrt(seq_power_norm[indices])

    # Construct the sequence.
    if n_taps == 1:
        gains = response[0, 0] if r_ind is None else response[r_ind, 0]
        seq = np.zeros(indices[-1] + 2, dtype=np.float64)
        np.add.at(seq, indices, scale * gains)
    else:
        chosen_response = (
            np.broadcast_to(response[0], (len(indices), n_taps))
            if r_ind is None
            else response[r_ind, :]
        )
        weighted_irs = np.ascontiguousarray(
            chosen_response * scale[:, None], dtype=np.float64
        )
        seq = np.zeros(indices[-1] + n_taps + 1, dtype=np.float64)
        libroom.delay_sum(
            weighted_irs,
            indices.astype(np.int32),
            seq,
            n_threads,
        )

    return seq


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

    # Get the maximum length from the histograms Sum vertically across octave
    # band for each value in histogram (7,2500) -> (2500). Set the number of
    # bins to one more than the location of the last non-zero element.
    def last_el(x):
        return 0 if len(x) == 0 else x[-1] + 1

    n_bins = max(last_el(np.nonzero(h.sum(axis=0))[0]) for h in histograms)

    if n_bins == 0:
        # The histogram is all zeros, there is no RIR to build
        # we return only an RIR that contains the default delay.
        return np.zeros(fdl // 2)

    t_max = n_bins * hist_bin_size

    # N changes here, the length of RIR changes if we apply RT method.
    # the number of samples needed
    # round up to multiple of the histogram bin size
    # add the lengths of the fractional delay filter

    hbss = int(hist_bin_size_samples)

    fdl2 = fdl // 2  # delay due to fractional delay filter
    # make the length a multiple of the bin size
    n_bins = math.ceil(t_max * fs / hbss)
    N = n_bins * hbss

    # Consolidate the histograms in a single array.
    # Shape: (directions, bands, bins)
    hist_all = adjust_length_and_stack(histograms, n_bins)
    n_dirs, n_bands, _ = hist_all.shape

    # Make a directional histogram aggregated over bands.
    hist_directions = np.sum(hist_all, axis=1)

    # Make a band histogram aggregated over directions.
    hist_bands = np.sum(hist_all, axis=0)

    # Directional gain.
    response = directional_responses["response"]
    if not directional_responses["is_impulse_response"]:
        if response.ndim == 1:
            response = np.broadcast_to(response[:, None], (n_dirs, 1))
        elif response.ndim == 2 and response.shape[1] == n_bands:
            response = octave_bands.synthesis(response)
        else:
            raise ValueError(
                f"Invalide response shape {response.shape} found "
                f"with n_bands != {response.shape[-1]}"
            )

    # This is the random sequence for the tail generation.
    t0, delta_times = poisson_sequence(volume_room, N / fs, c, t0=t0, rng=rng)
    seq = directional_sequence(
        t0,
        delta_times,
        response,
        hist_directions,
        hist_bin_size,
        fs,
        rng=rng,
        num_threads=num_threads,
    )
    # Limit the length of the sequence to what is covered by the histogram.
    seq = seq[:N]

    if n_bands > 1:
        seq_bands = octave_bands.analysis(seq).T
    else:
        seq_bands = seq[None, :]

    # Linearly interpolate all band histograms in one vectorized pass.
    # Clamp to non-negative: linear interpolation can produce tiny negatives
    # from floating-point noise; sqrt of a negative yields NaN which downstream
    # IIR filters (e.g. the high-pass in compute_rir) propagate to the entire RIR.
    hist_interp = interp_hist(hist_bands, N)
    rir_bands = seq_bands * np.sqrt(np.maximum(hist_interp, 0.0))

    if air_abs_coeffs is not None:
        if rir_bands.shape[0] == 1:
            # Do the octave band analysis if it was not done in the first step.
            rir_bands = np.atleast_2d(octave_bands.analysis(rir_bands[0, :]).T)

        air_abs = np.exp(
            -0.5 * air_abs_coeffs[:, None] * np.arange(N)[None, :] / fs * c
        )

        rir_bands *= air_abs

    # Pad half a fractional delay filter for compatibility with the ISM.
    return np.pad(np.sum(rir_bands, axis=0), (fdl2, 0))
