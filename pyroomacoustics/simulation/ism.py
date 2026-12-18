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
Internal routines used for simulation using the image source method. In
particular, how to transform the image sources, attenuations, etc, obtained
from the core simulation engine into impulse responses.
"""

import math

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import fftconvolve, hilbert

from .. import doa, libroom
from ..parameters import constants
from ..utilities import angle_function


def multi_convolve(*signals, workers=None):
    max_len = signals[0].shape[-1]
    shape = signals[0].shape[:-1]
    for s in signals[1:]:
        if shape != s.shape[:-1]:
            raise ValueError("All signals to convolve should have same batch shape")

        max_len = max_len + s.shape[-1] - 1

    pow2_len = 2 ** math.ceil(np.log2(max_len))
    if workers is not None and workers == 0:
        workers = 1

    # Promote mixed dtypes cleanly while keeping pure-float32 inputs in float32.
    common_dtype = np.result_type(*[s.dtype for s in signals])
    fft_dtype = np.float32 if common_dtype == np.float32 else np.float64

    fd = sp_fft.rfft(
        np.asarray(signals[0], dtype=fft_dtype), axis=-1, n=pow2_len, workers=workers
    )
    for s in signals[1:]:
        fd *= sp_fft.rfft(
            np.asarray(s, dtype=fft_dtype), axis=-1, n=pow2_len, workers=workers
        )

    conv = sp_fft.irfft(fd, axis=-1, n=pow2_len, workers=workers, overwrite_x=True)
    conv = conv[..., :max_len]

    return conv


def apply_air_aborption(
    oct_band_amplitude,
    air_abs_coeffs,
    distance,
):
    air_abs_factor = np.exp(-0.5 * air_abs_coeffs[:, None] * distance)
    return oct_band_amplitude * air_abs_factor


def interpolate_octave_bands(
    octave_bands,
    att_in_octave_bands,
    min_phase=True,
):
    """
    Convert octave band dampings to dft scale, interpolates octave band values to full dft scale values.

    Parameters
    ----------
    octave_bands: OctaveBands
        The octave bands object that contains the filters
    att_in_octave_band : np.ndarray
        Dampings in octave band Shape : (no_of_octave_band)
    air_abs_band : np.ndarray
        air absorption in octave band Shape : (no_of_octave_band)
    min_phase : Boolean
        decides if the final filter is minimum phase (causal) or (non-causal) linear phase sinc filter

    Returns:
    -------------
    att_in_dft_scale : np.ndarray
        Dampings in octave bands interpolated to full scale frequency domain.

    """
    att_in_dft_scale = np.einsum(
        "bi,fb->if", att_in_octave_bands, octave_bands.filters_freq_domain
    )

    if min_phase:
        att_in_dft_scale += (
            1e-07  # To avoid divide by zero error when performing hilbert transform.
        )
        m_p = np.imag(-hilbert(np.log(np.abs(att_in_dft_scale)), axis=-1))
        att_in_dft_scale = np.abs(att_in_dft_scale) * np.exp(1j * m_p)

    ir = np.fft.ifft(att_in_dft_scale, n=octave_bands.n_fft, axis=-1).real

    return ir


def compute_ism_rir(
    src,
    mic,
    mic_dir,
    src_directions,
    is_visible,
    fdl,
    c,
    fs,
    octave_bands,
    min_phase=True,
    air_abs_coeffs=None,
    sinc_lut_granularity=None,
    num_threads=None,
):
    """
    Compute the image source method part of the room impulse response
    between one source and one microphone.

    Parameters
    ----------
    src: SoundSource
        The source, with its ``images``, ``damping`` and ``directivity``
        attributes filled by ``Room.image_source_model``.
    mic: numpy.ndarray
        The location of the microphone, shape ``(dim,)``.
    mic_dir: Directivity or None
        The directivity of the microphone, if any.
    src_directions: numpy.ndarray
        The directions from the source to the microphone for every image
        source, shape ``(dim, n_images)``.
    is_visible: numpy.ndarray
        Boolean mask of shape ``(n_images,)`` selecting the image sources
        visible from the microphone. ``Room.image_source_model`` stores an
        all-zero integer array instead when not even the direct path is
        visible; only the truth value of the entries is used here, so both
        forms work.
    fdl: int
        The length of the fractional delay filter in samples.
    c: float
        The speed of sound.
    fs: int
        The sampling frequency.
    octave_bands: OctaveBandsFactory
        The octave bands used for frequency-dependent attenuation.
    min_phase: bool, optional
        If ``True`` (default), use minimum-phase filters for the octave bands.
    air_abs_coeffs: numpy.ndarray or None, optional
        The air absorption coefficients per octave band, if any.

    Returns
    -------
    numpy.ndarray
        The impulse response, a one-dimensional ``float32`` array. If no
        image source is visible, it is all zeros and ``fdl`` samples long.
    """
    fdl2 = fdl // 2

    if not np.any(is_visible):
        # No image source is visible from this microphone (issue #441). Check
        # before indexing: an all-zero int32 mask would select image 0.
        return np.zeros(fdl, dtype=np.float32)

    images = src.images[:, is_visible]
    att = src.damping[:, is_visible]

    dist = np.sqrt(
        np.sum((images - mic[:, None]) ** 2, axis=0)
    )  # Calculate distance between image sources and for each microphone

    # dist shape (n) : n0 of image sources
    time = dist / c  # Calculate time of arrival for each image source

    oct_band_amplitude = att / dist
    full_band_imp_resp = []

    if air_abs_coeffs is not None:
        oct_band_amplitude = apply_air_aborption(
            oct_band_amplitude, air_abs_coeffs, dist
        )

    if mic_dir is not None:
        angle_function_array = angle_function(images, mic)
        azimuth_m = angle_function_array[0]
        colatitude_m = angle_function_array[1]
        mic_gain = mic_dir.get_response(
            azimuth=azimuth_m,
            colatitude=colatitude_m,
            degrees=False,
        )

        if mic_dir.is_impulse_response:
            full_band_imp_resp.append(mic_gain)
        else:
            oct_band_amplitude *= mic_gain

    if src.directivity is not None:
        azimuth_s, colatitude_s, _ = doa.cart2spher(src_directions[:, is_visible])
        src_gain = src.directivity.get_response(
            azimuth=azimuth_s,
            colatitude=colatitude_s,
            degrees=False,
        )

        if src.directivity.is_impulse_response:
            full_band_imp_resp.append(src_gain)
        else:
            oct_band_amplitude *= src_gain

    # there should be 3 possibile shapes for the gains
    # 1) (n_images,) for freq flat sources
    # 2) (n_images, n_octave_bands) for directivites defined by octave bands
    # 3) (n_images, n_taps) for directivites defined as impulse responses
    # Cases 2-3 are ambiguous, although we will usually have no_of_octave_bands == 7
    # and n_taps > 7.
    # This is disambiguated by the ``Directivity.is_impulse_response`` attribute.
    #
    # Then, we can have damping coefficients either
    # 1) (1, n_images) flat
    # 2) (n_octave_bands, n_images) per octave bands
    #
    # flat/octave bands
    # 1) mic_gain * src_gain * damping
    # 2) run rir_builder
    #
    # with impulse response
    # 1) compute flat/oct. bands gains
    #    mic_gain * damping or src_gain * damping or damping
    # 2) compute impulse response part
    #    mic_gain or src_gain or convolve(mic_gain, src_gain)
    # 3) run the dft_scale_rir_calc routine

    n_bands = oct_band_amplitude.shape[0]

    lut_gran = (
        constants.get("sinc_lut_granularity")
        if sinc_lut_granularity is None
        else sinc_lut_granularity
    )
    raw_threads = constants.get("num_threads") if num_threads is None else num_threads
    n_threads = max(1, int(raw_threads or 1))

    if len(full_band_imp_resp) > 0:
        # Case 3) Full band RIR construction
        sample_frac = time * fs
        time_ip = np.floor(sample_frac).astype(np.int32)
        time_fp = (sample_frac - time_ip).astype(np.float32)

        # create fractional delay filters
        frac_delays = np.zeros((time_fp.shape[0], fdl), dtype=np.float32)
        libroom.fractional_delay(
            frac_delays,
            time_fp,
            lut_gran,
            n_threads,
        )
        full_band_imp_resp.append(frac_delays)

        # convolve all the impulse responses in float32 (matching the float32 RIR output)
        full_band_f32 = [
            np.asarray(arr, dtype=np.float32) for arr in full_band_imp_resp
        ]
        if n_bands == 1:
            irs = multi_convolve(*full_band_f32, workers=n_threads)
            irs *= np.asarray(oct_band_amplitude.T, dtype=np.float32)

        else:
            ir_att = octave_bands.synthesis(
                np.asarray(oct_band_amplitude.T, dtype=np.float32),
                min_phase=min_phase,
            )
            full_band_f32.append(np.asarray(ir_att, dtype=np.float32))
            irs = multi_convolve(*full_band_f32, workers=n_threads)

        # now overlap-add all the short impulse responses
        n_max = int(time_ip.max() + irs.shape[1])
        rir = np.zeros(n_max, dtype=np.float32)
        libroom.delay_sum(
            np.ascontiguousarray(irs, dtype=np.float32), time_ip, rir, n_threads
        )

        if n_bands > 1 and not min_phase:
            # we want to trim the extra samples introduced by the octave
            # band filters
            s = octave_bands.n_fft // 2
            rir = rir[s:]

    else:
        # Case 1) or 2)
        # Single- or Octave-bands RIR construction

        # we add the delay due to the factional delay filter to
        # the arrival times to avoid problems when propagation
        # is shorter than the delay to to the filter
        # hence: time + fdl2
        # Note: for case 3), the fractional delays are applied as filter
        # so that the delay should not be applied to the times directly
        delay = fdl2 / fs
        time += delay

        # The image source which takes the most time to arrive to this
        # particular microphone
        t_max = time.max()

        # Here we create an array of the right length to
        # receiver the full RIR
        # The +1 is due to some rare cases where numerical
        # errors push the last sample over the end of the
        # array
        N = int(math.ceil(t_max * fs + fdl2 + 1)) + 1

        n_bands = oct_band_amplitude.shape[0]
        time_f32 = time.astype(np.float32, copy=False)
        if n_bands == 1:
            rir = np.zeros(N, dtype=np.float32)
            libroom.rir_builder(
                rir,
                time_f32,
                oct_band_amplitude[0].astype(np.float32, copy=False),
                fs,
                fdl,
                lut_gran,
                n_threads,
            )
        else:
            ir_bands = np.zeros((n_bands, N), dtype=np.float32)
            libroom.rir_builder(
                ir_bands,
                time_f32,
                np.ascontiguousarray(oct_band_amplitude, dtype=np.float32),
                fs,
                fdl,
                lut_gran,
                n_threads,
            )
            rir = octave_bands.combine_bands(ir_bands, workers=n_threads)

    return rir
