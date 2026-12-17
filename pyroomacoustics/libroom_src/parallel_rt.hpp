/*
 * Dynamic deterministic chunked ray-tracing scheduler for libroom.
 * Copyright (C) 2026  Robin Scheibler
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
 */
#ifndef __PARALLEL_RT_HPP__
#define __PARALLEL_RT_HPP__

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "common.hpp"

namespace detail {

struct ThreadJoinGuard {
  std::vector<std::thread> &threads;
  explicit ThreadJoinGuard(std::vector<std::thread> &t) : threads(t) {}
  ThreadJoinGuard(const ThreadJoinGuard &) = delete;
  ThreadJoinGuard &operator=(const ThreadJoinGuard &) = delete;
  ~ThreadJoinGuard() {
    for (auto &th : threads) {
      if (th.joinable()) th.join();
    }
  }
};

/*
 * SplitMix64 integer mixer (Steele, Lea, and Flood, 2014).
 * Scrambles a (seed, chunk_index) combination with full bit avalanche to
 * produce independent, well-distributed 64-bit seeds for per-chunk
 * std::mt19937_64 instances in run_parallel_ray_chunks (avoiding correlated
 * outputs from sequential integer seeds).
 */
inline std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

constexpr size_t kRayChunkSize = 64;

inline std::uint64_t ray_chunk_seed(std::uint64_t base_seed, size_t chunk_id) {
  return splitmix64(base_seed ^ (static_cast<std::uint64_t>(chunk_id) *
                                 0x9e3779b97f4a7c15ULL));
}

struct RayScratch {
  Eigen::ArrayXf ray_energy;
  Eigen::ArrayXf transmitted;
  Eigen::ArrayXf specular_part;
  Eigen::ArrayXf energy;
  Eigen::ArrayXf scat_trans;
  explicit RayScratch(size_t n_bands)
      : ray_energy(n_bands),
        transmitted(n_bands),
        specular_part(n_bands),
        energy(n_bands),
        scat_trans(n_bands) {}
};

struct RTHitMeta {
  size_t col;
  std::uint32_t mic;
  std::uint32_t dir;
};

struct ChunkHitBuffer {
  std::vector<RTHitMeta> meta;
  std::vector<float> values;

  void clear() {
    meta.clear();
    values.clear();
  }

  void push(size_t mic, int dir, size_t col, const Eigen::ArrayXf &energy) {
    if (dir < 0) return;
    meta.push_back({col, static_cast<std::uint32_t>(mic),
                    static_cast<std::uint32_t>(dir)});
    const float *src = energy.data();
    values.insert(values.end(), src, src + energy.size());
  }
};

/*
 * Dynamic deterministic chunked ray-tracing executor.
 *
 * Chunks of `kRayChunkSize` rays are claimed dynamically from a shared work
 * counter so fast Performance cores never stall behind slower Efficiency cores
 * on hybrid CPUs (e.g., Apple Silicon). Each chunk `c` is seeded exclusively
 * from `(base_seed, c)`, and completed chunks are drained into the target
 * histograms in strict ascending chunk order `c = 0, 1, ..., n_chunks - 1`.
 *
 * Properties:
 * - Bit-for-bit identical histograms regardless of `num_threads` or OS thread
 *   scheduling.
 * - Single set of destination histograms (no `n_workers` copies of directional
 *   histogram grids).
 * - Fixed O(max_window) ring buffer and capped free-list preventing unbounded
 *   memory growth if a worker is preempted by the OS.
 */
template <typename TraceRayFn, typename ApplyHitFn>
void run_parallel_ray_chunks(size_t n_rays, size_t num_threads,
                             std::uint64_t base_seed, size_t n_bands,
                             TraceRayFn &&trace_ray, ApplyHitFn &&apply_hit) {
  if (n_rays == 0) return;

  const size_t n_chunks = 1 + (n_rays - 1) / kRayChunkSize;
  const size_t n_workers =
      std::max<size_t>(1, std::min(num_threads, n_chunks));

  // Single-threaded fast path: log directly to destination histograms with zero
  // buffering or synchronization overhead.
  if (n_workers == 1) {
    std::mt19937_64 chunk_rng;
    RayScratch scratch(n_bands);
    for (size_t c = 0; c < n_chunks; ++c) {
      chunk_rng.seed(ray_chunk_seed(base_seed, c));
      const size_t r0 = c * kRayChunkSize;
      const size_t r1 = std::min(r0 + kRayChunkSize, n_rays);
      for (size_t r = r0; r < r1; ++r) {
        trace_ray(r, chunk_rng, nullptr, scratch);
      }
    }
    return;
  }

  // Sliding window caps maximum pending chunks so peak memory stays bounded
  // while remaining far wider than typical P/E-core speed skew so P-cores never
  // stall. All in-flight chunks satisfy next_merge <= c < next_merge + max_window,
  // so a fixed ring buffer of size max_window holds them in O(max_window) space.
  const size_t max_window = std::max<size_t>(64, n_workers * 16);
  const size_t max_pool = n_workers * 2;

  std::mutex state_mutex;
  std::condition_variable window_cv;
  size_t next_chunk = 0;
  size_t next_merge = 0;
  size_t n_waiters = 0;
  bool draining = false;
  bool abort_flag = false;

  std::vector<std::unique_ptr<ChunkHitBuffer>> ready_ring(max_window);
  std::vector<std::unique_ptr<ChunkHitBuffer>> free_pool;
  free_pool.reserve(max_pool);

  std::exception_ptr first_exc = nullptr;

  auto apply_buffer = [&](const ChunkHitBuffer &buf) {
    const size_t n_hits = buf.meta.size();
    const float *val_ptr = buf.values.data();
    const Eigen::Index nb = static_cast<Eigen::Index>(n_bands);
    for (size_t h = 0; h < n_hits; ++h) {
      const RTHitMeta &m = buf.meta[h];
      apply_hit(m.mic, m.dir, m.col, val_ptr, nb);
      val_ptr += n_bands;
    }
  };

  auto worker = [&]() {
    try {
      std::mt19937_64 chunk_rng;
      RayScratch scratch(n_bands);
      std::unique_ptr<ChunkHitBuffer> buf;

      while (true) {
        size_t c = 0;
        {
          std::unique_lock<std::mutex> lock(state_mutex);
          if (!abort_flag && next_chunk < n_chunks &&
              (next_chunk - next_merge) >= max_window) {
            ++n_waiters;
            window_cv.wait(lock, [&]() {
              return abort_flag || next_chunk >= n_chunks ||
                     (next_chunk - next_merge) < max_window;
            });
            --n_waiters;
          }
          if (abort_flag || next_chunk >= n_chunks) {
            break;
          }
          c = next_chunk++;
          if (!buf && !free_pool.empty()) {
            buf = std::move(free_pool.back());
            free_pool.pop_back();
          }
        }

        if (!buf) {
          buf = std::make_unique<ChunkHitBuffer>();
        } else {
          buf->clear();
        }
        chunk_rng.seed(ray_chunk_seed(base_seed, c));
        const size_t r0 = c * kRayChunkSize;
        const size_t r1 = std::min(r0 + kRayChunkSize, n_rays);
        for (size_t r = r0; r < r1; ++r) {
          trace_ray(r, chunk_rng, buf.get(), scratch);
        }

        // Submit completed chunk `c`. If no thread is currently draining and
        // `next_merge` is available, this thread drains contiguous ready chunks
        // in strict ascending order without holding `state_mutex` during
        // histogram accumulation.
        std::unique_ptr<ChunkHitBuffer> to_drain;
        {
          std::lock_guard<std::mutex> lock(state_mutex);
          if (abort_flag) break;
          ready_ring[c % max_window] = std::move(buf);
          if (!draining && next_merge < n_chunks &&
              ready_ring[next_merge % max_window]) {
            draining = true;
            to_drain = std::move(ready_ring[next_merge % max_window]);
          }
        }

        while (to_drain) {
          apply_buffer(*to_drain);
          to_drain->clear();
          std::unique_ptr<ChunkHitBuffer> discard_buf;
          bool should_notify = false;
          {
            std::lock_guard<std::mutex> lock(state_mutex);
            if (free_pool.size() < max_pool) {
              free_pool.push_back(std::move(to_drain));
            } else {
              discard_buf = std::move(to_drain);
            }
            ++next_merge;
            should_notify = (n_waiters > 0);
            if (!abort_flag && next_merge < n_chunks &&
                ready_ring[next_merge % max_window]) {
              to_drain = std::move(ready_ring[next_merge % max_window]);
            } else {
              draining = false;
            }
          }
          // `discard_buf` (if any) is freed here outside `state_mutex`.
          if (should_notify) {
            window_cv.notify_all();
          }
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(state_mutex);
      if (!first_exc) first_exc = std::current_exception();
      abort_flag = true;
      window_cv.notify_all();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(n_workers - 1);
  {
    ThreadJoinGuard join_guard{threads};
    try {
      for (size_t t = 1; t < n_workers; ++t) {
        threads.emplace_back(worker);
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(state_mutex);
        abort_flag = true;
      }
      window_cv.notify_all();
      throw;
    }
    worker();
  }

  if (first_exc) std::rethrow_exception(first_exc);
}

}  // namespace detail

#endif  // __PARALLEL_RT_HPP__
