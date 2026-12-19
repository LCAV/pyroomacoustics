/*
 * Threaded function to build RIR from the locations and attenuations of image
 * sources Copyright (C) 2022  Robin Scheibler
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * You should have received a copy of the MIT License along with this program.
 * If not, see <https://opensource.org/licenses/MIT>.
 */

#include "rir_builder.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// A constexpr function to give PI as float or double
template <class T>
constexpr T get_pi() {
  return T(3.14159265358979323846);
} /* pi */

struct RirThreadJoinGuard {
  std::vector<std::thread> &threads;
  ~RirThreadJoinGuard() {
    for (auto &th : threads) {
      if (th.joinable()) th.join();
    }
  }
};

void require_writeable_c_contiguous(const py::array &arr, const char *name) {
  if ((arr.flags() & py::array::c_style) == 0 || !arr.writeable()) {
    throw std::runtime_error(
        std::string(name) + " must be a writeable C-contiguous array");
  }
}

// Cached, transposed, Hann-windowed sinc LUT.
// Row `bin` holds the `fdl` filter taps contiguously for unit-stride SIMD FMA:
//   h(bin, x_off, k) = table[bin * fdl + k] + x_off * slope[bin * fdl + k]
template <class T>
struct SincLUT {
  size_t fdl;
  size_t lut_gran;
  std::vector<T> table;  // (2 * lut_gran + 1) * fdl
  std::vector<T> slope;  // (2 * lut_gran + 1) * fdl
};

template <class T>
std::shared_ptr<const SincLUT<T>> get_sinc_lut(size_t fdl, size_t lut_gran) {
  static std::mutex cache_mutex;
  static std::map<std::pair<size_t, size_t>, std::shared_ptr<const SincLUT<T>>>
      cache;

  const auto key = std::make_pair(fdl, lut_gran);
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }

  const T pi = get_pi<T>();
  const size_t fdl2 = (fdl - 1) / 2;
  const size_t lut_size = (fdl + 2) * lut_gran + 1;
  const T lut_delta = T(1.0) / T(lut_gran);

  std::vector<T> sinc_lut(lut_size);
  T n = -T(fdl2) - T(1.0);
  for (size_t idx = 0; idx < lut_size; n += lut_delta, ++idx) {
    if (n == T(0.0))
      sinc_lut[idx] = T(1.0);
    else
      sinc_lut[idx] = std::sin(pi * n) / (pi * n);
  }

  std::vector<T> hann(fdl);
  if (fdl == 1) {
    hann[0] = T(1.0);
  } else {
    for (size_t k = 0; k < fdl; ++k) {
      hann[k] = T(0.5) - T(0.5) * std::cos((pi * T(2 * k)) / T(fdl - 1));
    }
  }

  auto lut = std::make_shared<SincLUT<T>>();
  lut->fdl = fdl;
  lut->lut_gran = lut_gran;
  // Support fractional delays in [-1, 1] (i.e. (1 - delay) in [0, 2]), matching
  // both rir_builder ([0, 1)) and fractional_delay ([-0.5, 0.5]).
  const size_t n_bins = 2 * lut_gran + 1;
  lut->table.resize(n_bins * fdl);
  lut->slope.resize(n_bins * fdl);

  for (size_t bin = 0; bin < n_bins; ++bin) {
    T *t_row = lut->table.data() + bin * fdl;
    T *s_row = lut->slope.data() + bin * fdl;
    for (size_t k = 0; k < fdl; ++k) {
      const size_t pos = bin + k * lut_gran;
      const T h = hann[k];
      t_row[k] = h * sinc_lut[pos];
      s_row[k] = h * (sinc_lut[pos + 1] - sinc_lut[pos]);
    }
  }

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto &slot = cache[key];
    if (!slot) slot = lut;
    return slot;
  }
}

/*
 * Accumulate a chunk [t_start, t_end) of single-band impulse arrivals into
 * `out_buf` using linear interpolation over the transposed Hann-windowed sinc
 * LUT (`table`, `slope`).
 *
 * Parameters
 * ----------
 * tim_ptr  : Arrival times in seconds (length >= t_end).
 * alp_ptr  : Per-arrival scalar amplitudes (length >= t_end).
 * table    : Flattened LUT base rows, shape (2 * lut_gran + 1, fdl).
 * slope    : Flattened LUT linear-interpolation slopes, same shape as `table`.
 * out_buf  : Destination 1D RIR buffer; arrivals are summed in-place.
 * t_start  : Inclusive start index into `tim_ptr` / `alp_ptr`.
 * t_end    : Exclusive end index into `tim_ptr` / `alp_ptr`.
 * fs_f     : Sampling frequency in Hz.
 * fdl      : Fractional delay filter length (positive, odd).
 * fdl2     : Half filter length, (fdl - 1) / 2.
 * lut_gran : LUT subdivisions per sample interval.
 */
template <class T>
void accumulate_rir_chunk_1band(const T *tim_ptr, const T *alp_ptr,
                                const T *table, const T *slope, T *out_buf,
                                size_t t_start, size_t t_end, T fs_f,
                                size_t fdl, size_t fdl2, size_t lut_gran) {
  const T lut_gran_f = T(lut_gran);
  const T max_bin_f = T(2 * lut_gran);
  for (size_t idx = t_start; idx < t_end; ++idx) {
    const T sample_frac = fs_f * tim_ptr[idx];
    const T time_ip = std::floor(sample_frac);
    const T time_fp = sample_frac - time_ip;

    const T x_off_frac =
        std::clamp((T(1.0) - time_fp) * lut_gran_f, T(0.0), max_bin_f);
    const T lut_gran_off = std::floor(x_off_frac);
    const T x_off = x_off_frac - lut_gran_off;
    const size_t bin = static_cast<size_t>(lut_gran_off);

    const size_t f = static_cast<size_t>(static_cast<int64_t>(time_ip) -
                                         static_cast<int64_t>(fdl2));
    const T a = alp_ptr[idx];
    const T ax = a * x_off;
    const T *t_row = table + bin * fdl;
    const T *s_row = slope + bin * fdl;
    T *dst = out_buf + f;
    for (size_t k = 0; k < fdl; ++k) {
      dst[k] += a * t_row[k] + ax * s_row[k];
    }
  }
}

/*
 * Multi-band counterpart to `accumulate_rir_chunk_1band`: computes the
 * interpolated `fdl`-tap fractional-delay kernel once per arrival and
 * accumulates it into all `n_bands` rows of `out_buf`.
 *
 * Additional parameters (see `accumulate_rir_chunk_1band` for the rest)
 * ---------------------------------------------------------------------
 * alp_ptr : Row-major amplitudes of shape (n_bands, n_times).
 * out_buf : Row-major destination RIR buffer of shape (n_bands, rir_len).
 * n_bands : Number of frequency bands (rows of `alp_ptr` and `out_buf`).
 * n_times : Total number of arrivals (row stride of `alp_ptr`).
 * rir_len : Samples per band (row stride of `out_buf`).
 */
template <class T>
void accumulate_rir_chunk_multiband(const T *tim_ptr, const T *alp_ptr,
                                    const T *table, const T *slope, T *out_buf,
                                    size_t n_bands, size_t n_times,
                                    size_t rir_len, size_t t_start,
                                    size_t t_end, T fs_f, size_t fdl,
                                    size_t fdl2, size_t lut_gran) {
  const T lut_gran_f = T(lut_gran);
  const T max_bin_f = T(2 * lut_gran);
  constexpr size_t kStackFdl = 256;
  T stack_kernel[kStackFdl];
  std::vector<T> heap_kernel;
  T *kern = stack_kernel;
  if (fdl > kStackFdl) {
    heap_kernel.resize(fdl);
    kern = heap_kernel.data();
  }

  for (size_t idx = t_start; idx < t_end; ++idx) {
    const T sample_frac = fs_f * tim_ptr[idx];
    const T time_ip = std::floor(sample_frac);
    const T time_fp = sample_frac - time_ip;

    const T x_off_frac =
        std::clamp((T(1.0) - time_fp) * lut_gran_f, T(0.0), max_bin_f);
    const T lut_gran_off = std::floor(x_off_frac);
    const T x_off = x_off_frac - lut_gran_off;
    const size_t bin = static_cast<size_t>(lut_gran_off);

    const size_t f = static_cast<size_t>(static_cast<int64_t>(time_ip) -
                                         static_cast<int64_t>(fdl2));
    const T *t_row = table + bin * fdl;
    const T *s_row = slope + bin * fdl;
    for (size_t k = 0; k < fdl; ++k) {
      kern[k] = t_row[k] + x_off * s_row[k];
    }

    for (size_t b = 0; b < n_bands; ++b) {
      const T a = alp_ptr[b * n_times + idx];
      T *dst = out_buf + b * rir_len + f;
      for (size_t k = 0; k < fdl; ++k) {
        dst[k] += a * kern[k];
      }
    }
  }
}

}  // namespace

template <class T>
void threaded_rir_builder_impl(
    py::array_t<T> rir,
    const py::array_t<T, py::array::c_style | py::array::forcecast> &time,
    const py::array_t<T, py::array::c_style | py::array::forcecast> &alpha,
    double fs, size_t fdl, size_t lut_gran, size_t num_threads) {
  if (!std::isfinite(fs) || fs <= 0.0)
    throw std::runtime_error("sampling frequency fs must be finite and positive");
  if (fdl == 0 || fdl % 2 != 1)
    throw std::runtime_error(
        "the fractional filter length should be positive and odd");
  if (lut_gran == 0)
    throw std::runtime_error("lut_gran must be at least 1");
  if (time.ndim() != 1)
    throw std::runtime_error("time array must be 1D");

  const size_t n_times = static_cast<size_t>(time.shape(0));
  size_t n_bands = 1;
  size_t rir_len = 0;

  if (rir.ndim() == 1 && alpha.ndim() == 1) {
    rir_len = static_cast<size_t>(rir.shape(0));
    if (n_times != static_cast<size_t>(alpha.shape(0)))
      throw std::runtime_error("time and alpha arrays should have the same size");
  } else if (rir.ndim() == 2 && alpha.ndim() == 2) {
    n_bands = static_cast<size_t>(rir.shape(0));
    rir_len = static_cast<size_t>(rir.shape(1));
    if (static_cast<size_t>(alpha.shape(0)) != n_bands ||
        static_cast<size_t>(alpha.shape(1)) != n_times) {
      throw std::runtime_error(
          "2D rir and alpha shapes must be (n_bands, rir_len) and (n_bands, "
          "n_times)");
    }
  } else {
    throw std::runtime_error(
        "rir and alpha must both be 1D or both be 2D arrays");
  }

  if (n_times == 0 || n_bands == 0) return;

  const size_t fdl2 = (fdl - 1) / 2;

  const T *tim_ptr = time.data();
  const T *alp_ptr = alpha.data();
  T *rir_ptr = rir.mutable_data();

  T t_min = tim_ptr[0];
  T t_max = tim_ptr[0];
  for (size_t i = 0; i < n_times; ++i) {
    const T t = tim_ptr[i];
    if (!std::isfinite(t))
      throw std::runtime_error("time array must contain only finite values");
    if (t < t_min) t_min = t;
    if (t > t_max) t_max = t;
  }

  const int64_t min_sample =
      static_cast<int64_t>(std::floor(double(fs) * double(t_min))) -
      static_cast<int64_t>(fdl2);
  const int64_t max_sample =
      static_cast<int64_t>(std::ceil(double(fs) * double(t_max))) +
      static_cast<int64_t>(fdl2);

  if (min_sample < 0)
    throw std::runtime_error("minimum time recorded is less than 0");
  if (max_sample >= static_cast<int64_t>(rir_len))
    throw std::runtime_error(
        "the rir array is too small for the maximum time recorded");

  auto lut = get_sinc_lut<T>(fdl, lut_gran);
  const T *table = lut->table.data();
  const T *slope = lut->slope.data();
  const T fs_f = T(fs);

  // Release the GIL from here on
  py::gil_scoped_release release;

  constexpr size_t kMinWorkPerThread = 16384;
  const size_t total_work = n_times * n_bands;
  const size_t max_threads = std::max<size_t>(1, num_threads);
  const size_t n_workers = std::min<size_t>(
      max_threads, std::max<size_t>(1, total_work / kMinWorkPerThread));

  if (n_workers == 1) {
    if (n_bands == 1) {
      accumulate_rir_chunk_1band(tim_ptr, alp_ptr, table, slope, rir_ptr, 0,
                                 n_times, fs_f, fdl, fdl2, lut_gran);
    } else {
      accumulate_rir_chunk_multiband(tim_ptr, alp_ptr, table, slope, rir_ptr,
                                     n_bands, n_times, rir_len, 0, n_times,
                                     fs_f, fdl, fdl2, lut_gran);
    }
    return;
  }

  const size_t total_rir_elems = n_bands * rir_len;
  std::vector<T> rir_out(n_workers * total_rir_elems, T(0));
  const size_t block_size = (n_times + n_workers - 1) / n_workers;

  std::exception_ptr first_exc = nullptr;
  std::mutex exc_mutex;

  auto run_worker = [&](size_t t_idx) {
    try {
      const size_t t_start = t_idx * block_size;
      if (t_start >= n_times) return;
      const size_t t_end = std::min(t_start + block_size, n_times);
      T *buf = rir_out.data() + t_idx * total_rir_elems;
      if (n_bands == 1) {
        accumulate_rir_chunk_1band(tim_ptr, alp_ptr, table, slope, buf, t_start,
                                   t_end, fs_f, fdl, fdl2, lut_gran);
      } else {
        accumulate_rir_chunk_multiband(tim_ptr, alp_ptr, table, slope, buf,
                                       n_bands, n_times, rir_len, t_start,
                                       t_end, fs_f, fdl, fdl2, lut_gran);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
  };

  {
    std::vector<std::thread> threads;
    threads.reserve(n_workers - 1);
    RirThreadJoinGuard guard{threads};
    for (size_t t = 1; t < n_workers; ++t) {
      threads.emplace_back(run_worker, t);
    }
    run_worker(0);
  }

  if (first_exc) std::rethrow_exception(first_exc);

  // Merge worker buffers (cache-friendly sequential sweep per worker)
  for (size_t t = 0; t < n_workers; ++t) {
    const T *src = rir_out.data() + t * total_rir_elems;
    for (size_t idx = 0; idx < total_rir_elems; ++idx) {
      rir_ptr[idx] += src[idx];
    }
  }
}

void rir_builder(py::buffer rir, const py::buffer &time, const py::buffer &alpha,
                 double fs, size_t fdl, size_t lut_gran, size_t num_threads) {
  // dispatch to correct implementation depending on input type
  auto buf = pybind11::array::ensure(rir);
  if (!buf) throw std::runtime_error("wrong type array for rir builder");
  require_writeable_c_contiguous(buf, "rir");
  if (py::isinstance<py::array_t<float>>(buf)) {
    threaded_rir_builder_impl<float>(buf, time, alpha, fs, fdl, lut_gran,
                                     num_threads);
  } else if (py::isinstance<py::array_t<double>>(buf)) {
    threaded_rir_builder_impl<double>(buf, time, alpha, fs, fdl, lut_gran,
                                      num_threads);
  } else {
    throw std::runtime_error("wrong type array for rir builder");
  }
}

template <class T>
void threaded_delay_sum_impl(
    const py::array_t<T, py::array::c_style | py::array::forcecast> irs,
    const py::array_t<int, py::array::c_style | py::array::forcecast> delays,
    py::array_t<T> output, size_t num_threads) {
  if (irs.ndim() != 2) throw std::runtime_error("irs array must be 2D");
  if (delays.ndim() != 1) throw std::runtime_error("delays array must be 1D");
  if (output.ndim() != 1) throw std::runtime_error("output array must be 1D");

  const size_t n_irs = static_cast<size_t>(irs.shape(0));
  const size_t n_taps = static_cast<size_t>(irs.shape(1));
  const size_t out_len = static_cast<size_t>(output.shape(0));

  if (n_irs != static_cast<size_t>(delays.shape(0)))
    throw std::runtime_error("time and alpha arrays should have the same size");
  if (n_irs == 0 || n_taps == 0) return;

  const T *irs_ptr = irs.data();
  const int *del_ptr = delays.data();
  T *out_ptr = output.mutable_data();

  auto minmax = std::minmax_element(del_ptr, del_ptr + n_irs);
  if (*minmax.first < 0) throw std::runtime_error("delays should be positive");
  if (static_cast<int64_t>(*minmax.second) + static_cast<int64_t>(n_taps) >
      static_cast<int64_t>(out_len))
    throw std::runtime_error("the output buffer is too small");

  // release the GIL from here on
  py::gil_scoped_release release;

  constexpr size_t kMinTapsPerThread = 65536;
  const size_t max_threads = std::max<size_t>(1, num_threads);
  const size_t n_workers = std::min<size_t>(
      max_threads,
      std::max<size_t>(1, (n_irs * n_taps) / kMinTapsPerThread));

  if (n_workers == 1) {
    for (size_t idx = 0; idx < n_irs; ++idx) {
      const T *src = irs_ptr + idx * n_taps;
      T *dst = out_ptr + del_ptr[idx];
      for (size_t k = 0; k < n_taps; ++k) {
        dst[k] += src[k];
      }
    }
    return;
  }

  std::vector<T> out_buffers(n_workers * out_len, T(0));
  const size_t block_size = (n_irs + n_workers - 1) / n_workers;

  auto run_worker = [&](size_t t_idx) {
    const size_t t_start = t_idx * block_size;
    if (t_start >= n_irs) return;
    const size_t t_end = std::min(t_start + block_size, n_irs);
    T *buf = out_buffers.data() + t_idx * out_len;
    for (size_t idx = t_start; idx < t_end; ++idx) {
      const T *src = irs_ptr + idx * n_taps;
      T *dst = buf + del_ptr[idx];
      for (size_t k = 0; k < n_taps; ++k) {
        dst[k] += src[k];
      }
    }
  };

  {
    std::vector<std::thread> threads;
    threads.reserve(n_workers - 1);
    RirThreadJoinGuard guard{threads};
    for (size_t t = 1; t < n_workers; ++t) {
      threads.emplace_back(run_worker, t);
    }
    run_worker(0);
  }

  for (size_t t = 0; t < n_workers; ++t) {
    const T *src = out_buffers.data() + t * out_len;
    for (size_t idx = 0; idx < out_len; ++idx) {
      out_ptr[idx] += src[idx];
    }
  }
}

void delay_sum(const py::buffer irs, const py::buffer delays, py::buffer output,
               size_t num_threads) {
  // dispatch to correct implementation depending on output array type
  auto out_buf = pybind11::array::ensure(output);
  if (!out_buf) throw std::runtime_error("wrong type array for delay-sum");
  require_writeable_c_contiguous(out_buf, "output");
  if (py::isinstance<py::array_t<float>>(out_buf)) {
    threaded_delay_sum_impl<float>(irs, delays, out_buf, num_threads);
  } else if (py::isinstance<py::array_t<double>>(out_buf)) {
    threaded_delay_sum_impl<double>(irs, delays, out_buf, num_threads);
  } else {
    throw std::runtime_error("wrong type array for delay-sum");
  }
}

template <class T>
void threaded_directional_delay_sum_impl(
    const py::array_t<T, py::array::c_style | py::array::forcecast> response,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast>
        dir_indices,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast>
        delays,
    const py::array_t<T, py::array::c_style | py::array::forcecast> scales,
    py::array_t<T> output, size_t num_threads) {
  if (response.ndim() != 2)
    throw std::runtime_error("response array must be 2D");
  if (dir_indices.ndim() != 1)
    throw std::runtime_error("dir_indices array must be 1D");
  if (delays.ndim() != 1) throw std::runtime_error("delays array must be 1D");
  if (scales.ndim() != 1) throw std::runtime_error("scales array must be 1D");
  if (output.ndim() != 1) throw std::runtime_error("output array must be 1D");

  const size_t n_dirs = static_cast<size_t>(response.shape(0));
  const size_t n_taps = static_cast<size_t>(response.shape(1));
  const size_t n_deltas = static_cast<size_t>(delays.shape(0));
  const size_t out_len = static_cast<size_t>(output.shape(0));

  if (static_cast<size_t>(scales.shape(0)) != n_deltas)
    throw std::runtime_error("delays and scales must have the same length");

  const bool has_r_ind = (dir_indices.shape(0) > 0);
  if (has_r_ind && static_cast<size_t>(dir_indices.shape(0)) != n_deltas)
    throw std::runtime_error(
        "dir_indices must be empty or have the same length as delays");

  if (n_deltas == 0) return;
  if (n_dirs == 0)
    throw std::runtime_error("response must have at least one direction");

  const T *resp_ptr = response.data();
  const int32_t *r_ptr = has_r_ind ? dir_indices.data() : nullptr;
  const int32_t *del_ptr = delays.data();
  const T *sc_ptr = scales.data();
  T *out_ptr = output.mutable_data();

  auto minmax = std::minmax_element(del_ptr, del_ptr + n_deltas);
  if (*minmax.first < 0)
    throw std::runtime_error("delays should be non-negative");
  if (static_cast<int64_t>(*minmax.second) + static_cast<int64_t>(n_taps) >
      static_cast<int64_t>(out_len))
    throw std::runtime_error("the output buffer is too small");

  if (has_r_ind) {
    auto r_minmax = std::minmax_element(r_ptr, r_ptr + n_deltas);
    if (*r_minmax.first < 0 ||
        static_cast<size_t>(*r_minmax.second) >= n_dirs) {
      throw std::runtime_error("dir_indices out of bounds for response");
    }
  }

  if (n_taps == 0) return;

  py::gil_scoped_release release;

  if (n_taps == 1) {
    if (has_r_ind) {
      for (size_t idx = 0; idx < n_deltas; ++idx) {
        out_ptr[del_ptr[idx]] += sc_ptr[idx] * resp_ptr[r_ptr[idx]];
      }
    } else {
      const T r0 = resp_ptr[0];
      for (size_t idx = 0; idx < n_deltas; ++idx) {
        out_ptr[del_ptr[idx]] += sc_ptr[idx] * r0;
      }
    }
    return;
  }

  constexpr size_t kMinTapsPerThread = 65536;
  const size_t max_threads = std::max<size_t>(1, num_threads);
  const size_t n_workers = std::min<size_t>(
      max_threads,
      std::max<size_t>(1, (n_deltas * n_taps) / kMinTapsPerThread));

  auto accumulate_range = [&](size_t t_start, size_t t_end, T *buf) {
    for (size_t idx = t_start; idx < t_end; ++idx) {
      const size_t dir = has_r_ind ? static_cast<size_t>(r_ptr[idx]) : 0;
      const T s = sc_ptr[idx];
      const T *src = resp_ptr + dir * n_taps;
      T *dst = buf + del_ptr[idx];
      for (size_t k = 0; k < n_taps; ++k) {
        dst[k] += s * src[k];
      }
    }
  };

  if (n_workers == 1) {
    accumulate_range(0, n_deltas, out_ptr);
    return;
  }

  std::vector<T> out_buffers(n_workers * out_len, T(0));
  const size_t block_size = (n_deltas + n_workers - 1) / n_workers;

  auto run_worker = [&](size_t t_idx) {
    const size_t t_start = t_idx * block_size;
    if (t_start >= n_deltas) return;
    const size_t t_end = std::min(t_start + block_size, n_deltas);
    T *buf = out_buffers.data() + t_idx * out_len;
    accumulate_range(t_start, t_end, buf);
  };

  {
    std::vector<std::thread> threads;
    threads.reserve(n_workers - 1);
    RirThreadJoinGuard guard{threads};
    for (size_t t = 1; t < n_workers; ++t) {
      threads.emplace_back(run_worker, t);
    }
    run_worker(0);
  }

  for (size_t t = 0; t < n_workers; ++t) {
    const T *src = out_buffers.data() + t * out_len;
    for (size_t idx = 0; idx < out_len; ++idx) {
      out_ptr[idx] += src[idx];
    }
  }
}

void directional_delay_sum(const py::buffer response,
                           const py::buffer dir_indices,
                           const py::buffer delays, const py::buffer scales,
                           py::buffer output, size_t num_threads) {
  auto out_buf = pybind11::array::ensure(output);
  if (!out_buf)
    throw std::runtime_error("wrong type array for directional_delay_sum");
  require_writeable_c_contiguous(out_buf, "output");
  if (py::isinstance<py::array_t<float>>(out_buf)) {
    threaded_directional_delay_sum_impl<float>(response, dir_indices, delays,
                                               scales, out_buf, num_threads);
  } else if (py::isinstance<py::array_t<double>>(out_buf)) {
    threaded_directional_delay_sum_impl<double>(response, dir_indices, delays,
                                                scales, out_buf, num_threads);
  } else {
    throw std::runtime_error("wrong type array for directional_delay_sum");
  }
}

template <class T>
py::array_t<int32_t> sample_directional_cdf_impl(
    const py::array_t<T, py::array::f_style | py::array::forcecast> &hist,
    const py::array_t<int64_t, py::array::c_style | py::array::forcecast> &bins,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &z) {
  if (hist.ndim() != 2) throw std::runtime_error("hist array must be 2D");
  if (bins.ndim() != 1) throw std::runtime_error("bins array must be 1D");
  if (z.ndim() != 1) throw std::runtime_error("z array must be 1D");

  const size_t n_dirs = static_cast<size_t>(hist.shape(0));
  const size_t n_bins = static_cast<size_t>(hist.shape(1));
  const size_t n_deltas = static_cast<size_t>(bins.shape(0));
  if (static_cast<size_t>(z.shape(0)) != n_deltas)
    throw std::runtime_error("bins and z must have the same length");

  py::array_t<int32_t> result(static_cast<py::ssize_t>(n_deltas));
  if (n_deltas == 0) return result;
  if (n_dirs == 0 || n_bins == 0)
    throw std::runtime_error("hist must have positive dimensions");

  const T *hist_ptr = hist.data();
  const int64_t *bins_ptr = bins.data();
  const double *z_ptr = z.data();
  int32_t *out_ptr = result.mutable_data();

  bool monotonic = true;
  int64_t prev_b = bins_ptr[0];
  for (size_t i = 0; i < n_deltas; ++i) {
    const int64_t b = bins_ptr[i];
    if (b < 0 || static_cast<size_t>(b) >= n_bins) {
      throw std::runtime_error("bin index out of bounds for hist");
    }
    if (!std::isfinite(z_ptr[i])) {
      throw std::runtime_error("z array must contain only finite values");
    }
    if (b < prev_b) monotonic = false;
    prev_b = b;
  }

  {
    py::gil_scoped_release release;

    auto build_col_cdf = [&](size_t b, double *cdf_out) {
      const T *col = hist_ptr + b * n_dirs;
      double total = 0.0;
      for (size_t d = 0; d < n_dirs; ++d) {
        const double v = static_cast<double>(col[d]);
        if (!std::isfinite(v) || v < 0.0) {
          throw std::runtime_error(
              "hist must contain only finite non-negative values");
        }
        total += v;
        cdf_out[d] = total;
      }
      if (!std::isfinite(total)) {
        throw std::runtime_error("hist column sum overflowed to infinity");
      }
      if (total > 1e-10) {
        for (size_t d = 0; d < n_dirs; ++d) {
          cdf_out[d] /= total;
        }
        cdf_out[n_dirs - 1] = 1.0;
      } else {
        const double denom = static_cast<double>(n_dirs);
        for (size_t d = 0; d < n_dirs; ++d) {
          cdf_out[d] = static_cast<double>(d + 1) / denom;
        }
      }
    };

    std::vector<double> cdf(n_dirs);
    if (monotonic) {
      int64_t cur_bin = -1;
      for (size_t i = 0; i < n_deltas; ++i) {
        const int64_t b = bins_ptr[i];
        if (b != cur_bin) {
          build_col_cdf(static_cast<size_t>(b), cdf.data());
          cur_bin = b;
        }
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), z_ptr[i]);
        size_t idx = static_cast<size_t>(it - cdf.begin());
        if (idx >= n_dirs) idx = n_dirs - 1;
        out_ptr[i] = static_cast<int32_t>(idx);
      }
    } else {
      // Counting-sort deltas by bin in O(n_bins + n_deltas) memory so we only
      // ever need a single O(n_dirs) CDF buffer even for huge histograms.
      std::vector<size_t> counts(n_bins, 0);
      for (size_t i = 0; i < n_deltas; ++i) {
        ++counts[static_cast<size_t>(bins_ptr[i])];
      }
      std::vector<size_t> offsets(n_bins + 1, 0);
      for (size_t b = 0; b < n_bins; ++b) {
        offsets[b + 1] = offsets[b] + counts[b];
      }
      std::vector<size_t> cursor = offsets;
      std::vector<size_t> order(n_deltas);
      for (size_t i = 0; i < n_deltas; ++i) {
        const size_t b = static_cast<size_t>(bins_ptr[i]);
        order[cursor[b]++] = i;
      }
      for (size_t b = 0; b < n_bins; ++b) {
        const size_t start = offsets[b];
        const size_t end = offsets[b + 1];
        if (start == end) continue;
        build_col_cdf(b, cdf.data());
        for (size_t k = start; k < end; ++k) {
          const size_t orig_idx = order[k];
          const auto it =
              std::lower_bound(cdf.begin(), cdf.end(), z_ptr[orig_idx]);
          size_t idx = static_cast<size_t>(it - cdf.begin());
          if (idx >= n_dirs) idx = n_dirs - 1;
          out_ptr[orig_idx] = static_cast<int32_t>(idx);
        }
      }
    }
  }

  return result;
}

py::array_t<int32_t> sample_directional_cdf(const py::buffer hist,
                                            const py::buffer bins,
                                            const py::buffer z) {
  auto h_arr = pybind11::array::ensure(hist);
  if (!h_arr)
    throw std::runtime_error("wrong type array for sample_directional_cdf");
  if (py::isinstance<py::array_t<float>>(h_arr)) {
    return sample_directional_cdf_impl<float>(h_arr, bins, z);
  }
  return sample_directional_cdf_impl<double>(h_arr, bins, z);
}

template <class T>
void threaded_fractional_delay_impl(
    py::array_t<T> out,
    const py::array_t<T, py::array::c_style | py::array::forcecast> time,
    size_t lut_gran, size_t num_threads) {
  if (out.ndim() != 2)
    throw std::runtime_error("output array needs to be 2D");
  if (time.ndim() != 1)
    throw std::runtime_error("time array needs to be 1D");
  if (lut_gran == 0)
    throw std::runtime_error("lut_gran must be at least 1");
  if (time.shape(0) != out.shape(0))
    throw std::runtime_error(
        "time and output arrays should have the same size");

  const size_t n_times = static_cast<size_t>(time.shape(0));
  const size_t out_stride = static_cast<size_t>(out.shape(1));
  if (n_times == 0 || out_stride == 0) return;

  size_t fdl = out_stride;
  if (fdl % 2 == 0)  // force to be odd length
    fdl = fdl - 1;

  const T *tim_ptr = time.data();
  for (size_t i = 0; i < n_times; ++i) {
    if (!std::isfinite(tim_ptr[i]))
      throw std::runtime_error("time array must contain only finite values");
  }

  auto lut = get_sinc_lut<T>(fdl, lut_gran);
  const T *table = lut->table.data();
  const T *slope = lut->slope.data();
  T *out_ptr = out.mutable_data();
  const T lut_gran_f = T(lut_gran);
  const T max_bin_f = T(2 * lut_gran);

  // release the GIL from here on
  py::gil_scoped_release release;

  auto run_chunk = [&](size_t t_start, size_t t_end) {
    for (size_t idx = t_start; idx < t_end; ++idx) {
      const T x_off_frac =
          std::clamp((T(1.0) - tim_ptr[idx]) * lut_gran_f, T(0.0), max_bin_f);
      const T lut_gran_off = std::floor(x_off_frac);
      const T x_off = x_off_frac - lut_gran_off;
      const size_t bin = static_cast<size_t>(lut_gran_off);

      const T *t_row = table + bin * fdl;
      const T *s_row = slope + bin * fdl;
      T *dst = out_ptr + idx * out_stride;
      for (size_t k = 0; k < fdl; ++k) {
        dst[k] = t_row[k] + x_off * s_row[k];
      }
    }
  };

  constexpr size_t kMinTimesPerThread = 4096;
  const size_t max_threads = std::max<size_t>(1, num_threads);
  const size_t n_workers = std::min<size_t>(
      max_threads, std::max<size_t>(1, n_times / kMinTimesPerThread));

  if (n_workers == 1) {
    run_chunk(0, n_times);
    return;
  }

  const size_t block_size = (n_times + n_workers - 1) / n_workers;
  std::vector<std::thread> threads;
  threads.reserve(n_workers - 1);
  RirThreadJoinGuard guard{threads};
  for (size_t t = 1; t < n_workers; ++t) {
    const size_t t_start = t * block_size;
    if (t_start >= n_times) break;
    const size_t t_end = std::min(t_start + block_size, n_times);
    threads.emplace_back(run_chunk, t_start, t_end);
  }
  run_chunk(0, std::min(block_size, n_times));
}

void fractional_delay(py::buffer out, const py::buffer time, size_t lut_gran,
                      size_t num_threads) {
  // dispatch to correct implementation depending on input type
  auto buf = pybind11::array::ensure(out);
  if (!buf) throw std::runtime_error("wrong type array for fractional delays");
  require_writeable_c_contiguous(buf, "out");
  if (py::isinstance<py::array_t<float>>(buf)) {
    threaded_fractional_delay_impl<float>(buf, time, lut_gran, num_threads);
  } else if (py::isinstance<py::array_t<double>>(buf)) {
    threaded_fractional_delay_impl<double>(buf, time, lut_gran, num_threads);
  } else {
    throw std::runtime_error("wrong type array for fractional delays");
  }
}

namespace {

// Zeroth-order modified Bessel function of the first kind I_0(x).
constexpr double bessel_i0(double x) noexcept {
  const double half_x = 0.5 * x;
  const double half_x_sq = half_x * half_x;
  double sum = 1.0;
  double term = 1.0;
  for (int m = 1; m <= 25; ++m) {
    term *= half_x_sq / (static_cast<double>(m) * static_cast<double>(m));
    sum += term;
    if (term < 1e-17 * sum) break;
  }
  return sum;
}

struct VdlSincLut {
  size_t taps = 0;
  size_t phases = 0;
  // Shape: (phases + 1, taps) row-major. Row `p` evaluates x(m + p / phases)
  // via dot(sig[m - (taps/2 - 1) : m + taps/2 + 1], row[p]).
  std::vector<double> table;
};

std::shared_ptr<const VdlSincLut> get_vdl_sinc_lut(size_t taps, size_t phases) {
  static std::mutex cache_mutex;
  static std::map<std::pair<size_t, size_t>, std::shared_ptr<const VdlSincLut>>
      cache;

  const auto key = std::make_pair(taps, phases);
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
  }

  auto lut = std::make_shared<VdlSincLut>();
  lut->taps = taps;
  lut->phases = phases;
  lut->table.resize((phases + 1) * taps);

  constexpr double kBeta = 7.5;
  constexpr double kPi = 3.14159265358979323846;
  constexpr double inv_i0_beta = 1.0 / bessel_i0(kBeta);
  const double half_taps = 0.5 * static_cast<double>(taps);
  const int64_t left_offset = static_cast<int64_t>(taps / 2) - 1;

  for (size_t p = 0; p <= phases; ++p) {
    const double frac = static_cast<double>(p) / static_cast<double>(phases);
    double *row = lut->table.data() + p * taps;
    double row_sum = 0.0;
    for (size_t k = 0; k < taps; ++k) {
      const double x =
          static_cast<double>(static_cast<int64_t>(k) - left_offset) - frac;
      double s;
      if (std::abs(x) < 1e-12) {
        s = 1.0;
      } else {
        const double px = kPi * x;
        s = std::sin(px) / px;
      }
      const double ratio = x / half_taps;
      const double r2 = ratio * ratio;
      const double w =
          (r2 < 1.0) ? (bessel_i0(kBeta * std::sqrt(1.0 - r2)) * inv_i0_beta)
                     : 0.0;
      const double val = s * w;
      row[k] = val;
      row_sum += val;
    }
    if (std::abs(row_sum) > 1e-15) {
      const double inv_sum = 1.0 / row_sum;
      for (size_t k = 0; k < taps; ++k) {
        row[k] *= inv_sum;
      }
    }
  }

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto &slot = cache[key];
    if (!slot) slot = lut;
    return slot;
  }
}

}  // namespace

/*
 * Multi-threaded Kaiser-windowed sinc Variable Delay Line (VDL) renderer.
 *
 * Accumulates (`+=`) `n_paths` time-varying delayed & amplitude-modulated
 * replicas of `signals[signal_indices[p]]` into `output`. Control-rate delays
 * (in samples) and gains (at spacing `hop_samples`) are linearly interpolated
 * sample-by-sample, holding the last frame constant past the final control
 * timestamp so reverb/propagation tails ring out cleanly.
 *
 * Parallelized over disjoint output sample slices -> zero temporary buffers,
 * zero locks in the hot loop, and bit-for-bit identical output across any
 * `num_threads`.
 */
void vdl_render(const py::buffer signals_buf,
                const py::buffer signal_indices_buf,
                const py::buffer delays_buf, const py::buffer gains_buf,
                double hop_samples, py::buffer output_buf, size_t vdl_taps,
                size_t lut_phases, size_t num_threads) {
  auto signals =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          signals_buf);
  auto signal_indices =
      py::array_t<int32_t, py::array::c_style | py::array::forcecast>::ensure(
          signal_indices_buf);
  auto delays =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          delays_buf);
  auto gains =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          gains_buf);
  if (!py::isinstance<py::array>(output_buf)) {
    throw std::runtime_error(
        "vdl_render: output must be a writeable C-contiguous float64 numpy array.");
  }
  auto output_raw = py::cast<py::array>(output_buf);
  if (!signals || !signal_indices || !delays || !gains) {
    throw std::runtime_error("vdl_render: invalid buffer argument.");
  }
  require_writeable_c_contiguous(output_raw, "output");
  if (!py::isinstance<py::array_t<double>>(output_raw)) {
    throw std::runtime_error("vdl_render: output must be float64.");
  }
  auto output = py::cast<py::array_t<double>>(output_raw);

  if (signals.ndim() != 2)
    throw std::runtime_error("vdl_render: signals must be 2D.");
  if (signal_indices.ndim() != 1)
    throw std::runtime_error("vdl_render: signal_indices must be 1D.");
  if (delays.ndim() != 2)
    throw std::runtime_error("vdl_render: delays must be 2D.");
  if (gains.ndim() != 2)
    throw std::runtime_error("vdl_render: gains must be 2D.");
  if (output.ndim() != 1)
    throw std::runtime_error("vdl_render: output must be 1D.");
  if (!std::isfinite(hop_samples) || hop_samples <= 0.0 ||
      !std::isfinite(1.0 / hop_samples))
    throw std::runtime_error("vdl_render: hop_samples must be finite and > 0.");
  if (vdl_taps < 4 || (vdl_taps & 1) != 0 || vdl_taps > 65536)
    throw std::runtime_error(
        "vdl_render: vdl_taps must be an even int in [4, 65536].");
  if (lut_phases < 1 || lut_phases > (static_cast<size_t>(1) << 24))
    throw std::runtime_error(
        "vdl_render: lut_phases must be in [1, 16777216].");

  const size_t n_unique = static_cast<size_t>(signals.shape(0));
  const size_t n_in = static_cast<size_t>(signals.shape(1));
  const size_t n_paths = static_cast<size_t>(delays.shape(0));
  const size_t n_frames = static_cast<size_t>(delays.shape(1));
  const size_t n_out = static_cast<size_t>(output.shape(0));

  if (static_cast<size_t>(gains.shape(0)) != n_paths ||
      static_cast<size_t>(gains.shape(1)) != n_frames) {
    throw std::runtime_error(
        "vdl_render: gains shape must match delays shape.");
  }
  if (static_cast<size_t>(signal_indices.shape(0)) != n_paths) {
    throw std::runtime_error(
        "vdl_render: signal_indices length must match n_paths.");
  }
  if (n_paths == 0 || n_frames == 0 || n_in == 0 || n_out == 0) {
    return;
  }

  const int32_t *sig_idx_ptr = signal_indices.data();
  for (size_t p = 0; p < n_paths; ++p) {
    if (sig_idx_ptr[p] < 0 || static_cast<size_t>(sig_idx_ptr[p]) >= n_unique) {
      throw std::runtime_error(
          "vdl_render: signal_indices entry out of bounds.");
    }
  }

  const double *sig_base = signals.data();
  const double *del_base = delays.data();
  const double *gain_base = gains.data();
  double *out_ptr = output.mutable_data();

  const size_t total_ctrl = n_paths * n_frames;
  for (size_t i = 0; i < total_ctrl; ++i) {
    if (!std::isfinite(del_base[i])) {
      throw std::runtime_error("vdl_render: delays must contain only finite values.");
    }
    if (!std::isfinite(gain_base[i])) {
      throw std::runtime_error("vdl_render: gains must contain only finite values.");
    }
  }

  py::gil_scoped_release release;

  const auto lut = get_vdl_sinc_lut(vdl_taps, lut_phases);
  const double *lut_table = lut->table.data();
  const double phases_d = static_cast<double>(lut_phases);
  const int64_t left_offset = static_cast<int64_t>(vdl_taps / 2) - 1;
  const int64_t n_in_i64 = static_cast<int64_t>(n_in);
  const int64_t taps_i64 = static_cast<int64_t>(vdl_taps);
  const double m_min = static_cast<double>(left_offset - taps_i64 + 1);
  const double m_max = static_cast<double>(n_in_i64 + left_offset - 1);
  const double inv_hop = 1.0 / hop_samples;

  // Canonical frame start index, independent of thread slice boundaries,
  // guaranteeing zero skipped samples and bit-for-bit invariance across num_threads.
  auto frame_start = [hop_samples, n_out](size_t j) -> size_t {
    if (j == 0) return 0;
    const double v = std::ceil(static_cast<double>(j) * hop_samples);
    if (!std::isfinite(v) || v >= static_cast<double>(n_out)) return n_out;
    return (v > 0.0) ? static_cast<size_t>(v) : 0;
  };

  auto find_frame = [&](size_t sample_idx) -> size_t {
    double approx = std::floor(static_cast<double>(sample_idx) * inv_hop);
    size_t j = (!std::isfinite(approx) || approx >= static_cast<double>(n_frames - 1))
                   ? (n_frames - 1)
                   : static_cast<size_t>(std::max(0.0, approx));
    while (j > 0 && frame_start(j) > sample_idx) {
      --j;
    }
    while (j + 1 < n_frames && frame_start(j + 1) <= sample_idx) {
      ++j;
    }
    return j;
  };

  auto render_slice = [&](size_t n_begin, size_t n_end) {
    if (n_begin >= n_end) return;

    const size_t j_start = find_frame(n_begin);
    const size_t j_last = find_frame(n_end - 1);

    for (size_t p = 0; p < n_paths; ++p) {
      const double *sig = sig_base + static_cast<size_t>(sig_idx_ptr[p]) * n_in;
      const double *del_row = del_base + p * n_frames;
      const double *gain_row = gain_base + p * n_frames;

      for (size_t j = j_start; j <= j_last; ++j) {
        const size_t seg_begin = std::max(n_begin, frame_start(j));
        const size_t seg_end =
            (j + 1 < n_frames) ? std::min(n_end, frame_start(j + 1)) : n_end;
        if (seg_begin >= seg_end) continue;

        const double d0 = del_row[j];
        const double g0 = gain_row[j];
        const bool last_frame = (j + 1 >= n_frames);
        const double d1 = last_frame ? d0 : del_row[j + 1];
        const double g1 = last_frame ? g0 : gain_row[j + 1];

        if (g0 == 0.0 && g1 == 0.0) continue;

        const double frame_origin = static_cast<double>(j) * hop_samples;

        for (size_t n = seg_begin; n < seg_end; ++n) {
          double alpha =
              last_frame ? 0.0 : (static_cast<double>(n) - frame_origin) * inv_hop;
          if (alpha < 0.0) {
            alpha = 0.0;
          } else if (alpha > 1.0) {
            alpha = 1.0;
          }
          const double one_m_alpha = 1.0 - alpha;
          const double g = one_m_alpha * g0 + alpha * g1;
          if (g == 0.0) continue;

          const double delay = one_m_alpha * d0 + alpha * d1;
          const double t_read = static_cast<double>(n) - delay;
          const double m_d = std::floor(t_read);
          if (!std::isfinite(m_d) || m_d < m_min || m_d > m_max) continue;

          const double frac = t_read - m_d;
          const int64_t m = static_cast<int64_t>(m_d);
          const int64_t base = m - left_offset;

          if (base + taps_i64 <= 0 || base >= n_in_i64) continue;

          const size_t p_idx = static_cast<size_t>(
              std::clamp(std::llround(frac * phases_d), 0LL,
                         static_cast<long long>(lut_phases)));
          const double *row = lut_table + p_idx * vdl_taps;

          double acc = 0.0;
          if (base >= 0 && base + taps_i64 <= n_in_i64) {
            const double *s_ptr = sig + base;
            for (size_t k = 0; k < vdl_taps; ++k) {
              acc += s_ptr[k] * row[k];
            }
          } else {
            const int64_t k_lo = std::max<int64_t>(0, -base);
            const int64_t k_hi = std::min<int64_t>(taps_i64, n_in_i64 - base);
            for (int64_t k = k_lo; k < k_hi; ++k) {
              acc += sig[base + k] * row[static_cast<size_t>(k)];
            }
          }
          out_ptr[n] += g * acc;
        }
      }
    }
  };

  constexpr uint64_t kMinWorkPerThread = 131072;
  const size_t max_threads = std::max<size_t>(1, num_threads);
  const uint64_t total_work =
      static_cast<uint64_t>(n_paths) * static_cast<uint64_t>(n_out);
  const uint64_t est_workers = std::max<uint64_t>(1, total_work / kMinWorkPerThread);
  const size_t n_workers = static_cast<size_t>(
      std::min<uint64_t>(static_cast<uint64_t>(max_threads), est_workers));

  if (n_workers == 1) {
    render_slice(0, n_out);
    return;
  }

  const size_t block_size = (n_out + n_workers - 1) / n_workers;
  std::vector<std::thread> threads;
  threads.reserve(n_workers - 1);
  RirThreadJoinGuard guard{threads};
  for (size_t t = 1; t < n_workers; ++t) {
    const size_t b_start = t * block_size;
    if (b_start >= n_out) break;
    const size_t b_end = std::min(b_start + block_size, n_out);
    threads.emplace_back(render_slice, b_start, b_end);
  }
  render_slice(0, std::min(block_size, n_out));
}
