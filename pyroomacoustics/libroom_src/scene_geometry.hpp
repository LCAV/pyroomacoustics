/*
 * Immutable, thread-safe 3D Geometry and stateless simulation routines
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
 *
 * You should have received a copy of the MIT License along with this program.
 * If not, see <https://opensource.org/licenses/MIT>.
 */
#ifndef __SCENE_GEOMETRY_HPP__
#define __SCENE_GEOMETRY_HPP__

#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <nanoflann.hpp>
#include <random>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include "common.hpp"
#include "constants.hpp"
#include "geometry_utils.hpp"
#include "parallel_rt.hpp"
#include "room.hpp"
#include "wall.hpp"

using RowMatrixX3f = Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>;
using RowMatrixXf =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/*
 * Immutable, copyable, thread-safe directional bin grid with a shared KD-tree.
 * Multiple MicSpec3D instances (e.g. different positions or rotated head
 * orientations sharing a Fibonacci or SOFA grid) share a single DirectionGrid
 * with zero KD-tree rebuilds.
 */
struct DirectionGrid {
  using KDTree =
      nanoflann::KDTreeEigenMatrixAdaptor<MatrixXf, -1,
                                          nanoflann::metric_L2_Simple>;

  int n_dirs = 1;
  std::shared_ptr<const MatrixXf> directions;
  std::shared_ptr<const KDTree> kdtree;

  DirectionGrid() = default;

  explicit DirectionGrid(const MatrixXf &_directions) : n_dirs(1) {
    if (_directions.size() > 0 && _directions.cols() != 3) {
      throw std::invalid_argument(
          "DirectionGrid directions must have shape (n_dirs, 3).");
    }
    if (_directions.size() > 0 && !_directions.allFinite()) {
      throw std::invalid_argument("DirectionGrid directions must be finite.");
    }
    if (_directions.rows() > 1) {
      auto dir_ptr = std::make_shared<MatrixXf>(_directions);
      auto tree_ptr = std::make_shared<KDTree>(
          3, std::cref(*dir_ptr), 10 /* max leaf */);
      directions = std::move(dir_ptr);
      kdtree = std::move(tree_ptr);
      n_dirs = static_cast<int>(directions->rows());
    }
  }
};

/*
 * Immutable, copyable, thread-safe 3D microphone specification for ray tracing.
 * Holds location, an optional shared KD-tree over directional bin vectors, and
 * an optional inverse rotation matrix (R^T) mapping world-frame incoming ray
 * directions into the grid's local frame.
 */
struct MicSpec3D {
  using KDTree = DirectionGrid::KDTree;

  Vectorf<3> loc;
  int n_dirs = 1;
  std::shared_ptr<const MatrixXf> directions;
  std::shared_ptr<const KDTree> kdtree;
  Eigen::Matrix3f inv_rotation = Eigen::Matrix3f::Identity();
  bool has_rotation = false;

  explicit MicSpec3D(const Vectorf<3> &_loc) : loc(_loc), n_dirs(1) {
    if (!loc.allFinite()) {
      throw std::invalid_argument("MicSpec3D location must be finite.");
    }
  }

  MicSpec3D(const Vectorf<3> &_loc, const MatrixXf &_directions)
      : MicSpec3D(_loc, DirectionGrid(_directions)) {}

  MicSpec3D(const Vectorf<3> &_loc, const DirectionGrid &grid)
      : loc(_loc),
        n_dirs(grid.n_dirs),
        directions(grid.directions),
        kdtree(grid.kdtree) {
    if (!loc.allFinite()) {
      throw std::invalid_argument("MicSpec3D location must be finite.");
    }
  }

  MicSpec3D(const Vectorf<3> &_loc, const DirectionGrid &grid,
            const Eigen::Matrix3f &_inv_rotation)
      : MicSpec3D(_loc, grid) {
    if (!_inv_rotation.allFinite()) {
      throw std::invalid_argument("MicSpec3D inv_rotation must be finite.");
    }
    inv_rotation = _inv_rotation;
    has_rotation = true;
  }

  int get_dir_bin(const Vectorf<3> &origin) const {
    if (n_dirs == 1 || !kdtree) {
      return 0;
    }
    Vectorf<3> dir = (origin - loc).normalized();
    if (has_rotation) {
      dir = inv_rotation * dir;
    }
    MatrixXf::Index ret_index = 0;
    float out_dist_sqr = 0.0f;
    kdtree->query(dir.data(), 1, &ret_index, &out_dist_sqr);
    return static_cast<int>(ret_index);
  }
};

/*
 * Explicit, immutable parameters for a single stateless ray-tracing call.
 */
struct RTParams {
  float sound_speed = 343.f;
  float energy_thres = 1e-7f;
  float time_thres = 10.f;
  float receiver_radius = 0.5f;
  float hist_bin_size = 0.004f;
  bool is_hybrid_sim = true;
  int ism_order = 0;

  RTParams() = default;
  RTParams(float _sound_speed, float _energy_thres, float _time_thres,
           float _receiver_radius, float _hist_bin_size, bool _is_hybrid_sim,
           int _ism_order)
      : sound_speed(_sound_speed),
        energy_thres(_energy_thres),
        time_thres(_time_thres),
        receiver_radius(_receiver_radius),
        hist_bin_size(_hist_bin_size),
        is_hybrid_sim(_is_hybrid_sim),
        ism_order(_ism_order) {}
};

/*
 * Output of a stateless Image Source Model (ISM) query.
 */
struct ISMResult {
  int n_images = 0;
  Eigen::Matrix<float, 3, Eigen::Dynamic> images;
  Eigen::VectorXi orders;
  Eigen::Matrix<int, 3, Eigen::Dynamic> orders_xyz;
  Eigen::VectorXi gen_walls;
  Eigen::MatrixXf attenuations;
  MatrixXb visible_mics;
  Eigen::Matrix<float, 3, Eigen::Dynamic> source_directions;
  // Flat CSR reflection wall sequences in source->mic propagation order
  // (populated for general rooms; empty for shoebox rooms).
  Eigen::VectorXi wall_seq_data;
  Eigen::VectorXi wall_seq_offsets;
};

/*
 * Output of a stateless Ray Tracing (RT) query in compact marginal form:
 * - band_histograms[mic] has shape (n_bands, n_bins_m), trimmed to the last
 *   nonzero time bin (n_bins_m == 0 when no hits were recorded).
 * - dir_histograms[mic] has shape (n_dirs, n_bins_m), containing total
 *   broadband energy per (direction, time_bin), trimmed to n_bins_m.
 */
struct RTResult {
  std::vector<Eigen::ArrayXXf> band_histograms;
  std::vector<Eigen::ArrayXXf> dir_histograms;
};

/*
 * Output of a batch dynamic reflection-path visibility query over
 * `n_paths` wall sequences and `n_frames` control timestamps.
 */
struct PathVisibilityResult {
  // Shape: (n_paths, n_frames) row-major visibility mask.
  Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> visible;
  // Shape: (n_paths * n_frames, 3) unit departure vector from source (src -> first bounce).
  RowMatrixX3f src_depart_dirs;
  // Shape: (n_paths * n_frames, 3) unit arrival vector at mic (mic -> incoming wave).
  RowMatrixX3f mic_arrive_dirs;
};

/*
 * Immutable, thread-safe 3D room geometry and spatial acceleration structure.
 *
 * All simulation and spatial query methods are strictly `const` and operate
 * solely on stack/local memory and caller-supplied PRNG seeds.
 */
class Geometry {
 public:
  static constexpr int dim = 3;

  // Non-copyable because MeshBVH (tinybvh::BVH4_CPU) owns raw heap allocations.
  Geometry(const Geometry &) = delete;
  Geometry &operator=(const Geometry &) = delete;

  // Constructor for general 3D polygonal/mesh rooms.
  Geometry(const std::vector<Wall> &_walls, bool _is_convex = false)
      : walls_(_walls),
        is_convex_(_is_convex),
        is_shoebox_(false),
        shoebox_size_(Vectorf<3>::Zero()) {
    if (walls_.size() < 4) {
      throw std::runtime_error(
          "Error: The minimum number of walls in 3D is 4.");
    }

    // Harmonize frequency band counts across walls (broadcast single-band walls
    // when mixed with multi-band walls).
    size_t max_bands = 1;
    for (const auto &w : walls_) {
      max_bands = std::max(max_bands, w.get_n_bands());
    }
    for (auto &w : walls_) {
      if (w.get_n_bands() == 1 && max_bands > 1) {
        w.broadcast_bands_to(static_cast<int>(max_bands));
      } else if (w.get_n_bands() != max_bands) {
        throw std::runtime_error(
            "Error: All walls should have compatible numbers of frequency "
            "bands.");
      }
    }
    n_bands_ = max_bands;

    mesh_bvh_.build_from_walls(walls_);
    if (mesh_bvh_.empty()) {
      throw std::runtime_error(
          "Error: Failed to build BVH from walls (no valid triangles).");
    }
    compute_bounds();
  }

  // Constructor for axis-aligned 3D shoebox rooms.
  Geometry(const Vectorf<3> &_room_size,
           const Eigen::Array<float, Eigen::Dynamic, 6> &_absorption,
           const Eigen::Array<float, Eigen::Dynamic, 6> &_scattering)
      : is_convex_(true),
        is_shoebox_(true),
        shoebox_size_(_room_size),
        shoebox_absorption_(_absorption),
        shoebox_scattering_(_scattering) {
    if (!_room_size.allFinite() || _room_size.minCoeff() <= 0.f) {
      throw std::invalid_argument(
          "Error: ShoeBox dimensions must be finite and strictly positive.");
    }
    if (_absorption.rows() != _scattering.rows() || _absorption.rows() < 1) {
      throw std::invalid_argument(
          "Error: Absorption and scattering must have the same number of "
          "frequency bands (>= 1).");
    }
    if (!_absorption.allFinite() || _absorption.minCoeff() < 0.f ||
        _absorption.maxCoeff() > 1.f) {
      throw std::invalid_argument(
          "Error: ShoeBox absorption coefficients must be finite and in [0, 1].");
    }
    if (!_scattering.allFinite() || _scattering.minCoeff() < 0.f ||
        _scattering.maxCoeff() > 1.f) {
      throw std::invalid_argument(
          "Error: ShoeBox scattering coefficients must be finite and in [0, 1].");
    }
    n_bands_ = static_cast<size_t>(_absorption.rows());
    make_shoebox_walls(_room_size, _absorption, _scattering);
    bbox_min_ = Vectorf<3>::Zero();
    bbox_max_ = _room_size;
    max_dist_ = _room_size.norm() + 1.f;
  }

  // Read-only accessors
  const std::vector<Wall> &walls() const { return walls_; }
  bool is_convex() const { return is_convex_; }
  bool is_shoebox() const { return is_shoebox_; }
  const Vectorf<3> &shoebox_size() const { return shoebox_size_; }
  size_t n_bands() const { return n_bands_; }
  float max_dist() const { return max_dist_; }
  const Vectorf<3> &bbox_min() const { return bbox_min_; }
  const Vectorf<3> &bbox_max() const { return bbox_max_; }

  /*
   * Thread-safe, deterministic point-in-room test (uses local RNG only).
   */
  bool contains(const Vectorf<3> &point, bool include_borders = true) const {
    if (!point.allFinite()) {
      return false;
    }
    if (is_shoebox_) {
      if (include_borders) {
        return (point[0] >= 0.f && point[0] <= shoebox_size_[0] &&
                point[1] >= 0.f && point[1] <= shoebox_size_[1] &&
                point[2] >= 0.f && point[2] <= shoebox_size_[2]);
      } else {
        return (point[0] > 0.f && point[0] < shoebox_size_[0] &&
                point[1] > 0.f && point[1] < shoebox_size_[1] &&
                point[2] > 0.f && point[2] < shoebox_size_[2]);
      }
    }

    const float eps = libroom_eps;
    if (point[0] < bbox_min_[0] - eps || point[0] > bbox_max_[0] + eps ||
        point[1] < bbox_min_[1] - eps || point[1] > bbox_max_[1] + eps ||
        point[2] < bbox_min_[2] - eps || point[2] > bbox_max_[2] + eps) {
      return false;
    }

    // Exact border check: if `point` lies within `eps` of any wall polygon
    // (face interior, edge, or vertex), resolve `include_borders` directly.
    // Once this passes, `point` is guaranteed strictly > eps from all walls,
    // so BVH ray casting cannot suffer t < 0 boundary misses.
    for (const auto &w : walls_) {
      if (std::abs((point - w.origin).dot(w.normal)) <= eps) {
        Eigen::Vector2f flat_pt = w.basis.adjoint() * (point - w.origin);
        if (is_inside_2d_polygon(flat_pt, w.flat_corners) >= 0) {
          return include_borders;
        }
      }
    }

    // Local deterministic PRNG (zero global state, 100% thread-safe).
    std::mt19937_64 local_rng(0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<float> dist_z(-1.f, 1.f);
    std::uniform_real_distribution<float> dist_phi(0.f, constants::TWO_PI);

    // Fast BVH ray-casting parity test for points strictly off walls.
    {
      constexpr int max_attempts = 64;
      constexpr float edge_tol = 1e-4f;
      for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const float z = dist_z(local_rng);
        const float phi = dist_phi(local_rng);
        const float rho = std::sqrt(std::max(0.f, 1.f - z * z));
        const Vectorf<3> dir(rho * std::cos(phi), rho * std::sin(phi), z);

        size_t n_intersections = 0;
        bool ambiguous = false;
        float t_offset = 0.f;

        while (t_offset < max_dist_) {
          const float t_span = max_dist_ - t_offset;
          tinybvh::Ray ray(
              tinybvh::bvhvec3(point[0] + t_offset * dir[0],
                               point[1] + t_offset * dir[1],
                               point[2] + t_offset * dir[2]),
              tinybvh::bvhvec3(dir[0], dir[1], dir[2]), t_span);
          mesh_bvh_.bvh.Intersect(ray);
          if (ray.hit.t >= t_span) break;

          if (ray.hit.t < eps || ray.hit.u < edge_tol || ray.hit.v < edge_tol ||
              (1.f - ray.hit.u - ray.hit.v) < edge_tol) {
            ambiguous = true;
            break;
          }

          n_intersections++;
          t_offset += ray.hit.t + eps;
        }

        if (!ambiguous) {
          return (n_intersections % 2) == 1;
        }
      }
    }

    // Exact polygon fallback (also handles points lying directly on a wall).
    Vectorf<3> outside_point = bbox_min_;
    std::uniform_real_distribution<float> step_dist(0.015f, 0.85f);
    constexpr int max_iter = 200;
    for (int it = 0; it < max_iter; ++it) {
      outside_point[0] -= step_dist(local_rng);
      outside_point[1] -= step_dist(local_rng);
      outside_point[2] -= step_dist(local_rng);

      bool ambiguous = false;
      bool is_on_border = false;
      size_t n_intersections = 0;

      for (const auto &w : walls_) {
        const int res = w.intersects(outside_point, point);
        if (res > 0 && (res & static_cast<int>(Wall::Isect::ENDPT)) != 0) {
          is_on_border = true;
        } else if (res == static_cast<int>(Wall::Isect::BNDRY)) {
          ambiguous = true;
        }
        if (res >= 0) {
          n_intersections++;
        }
      }

      if (!ambiguous) {
        if (is_on_border) {
          return include_borders;
        }
        return (n_intersections % 2) == 1;
      }
    }

    return false;
  }

  /*
   * Stateless, thread-safe Image Source Model (ISM).
   * `mic_locs` has shape (n_mics, 3) (row-major).
   * When `num_threads > 1` on general 3D meshes, first-order reflection
   * subtrees are dynamically scheduled across worker threads and merged in
   * strict wall order for bit-for-bit determinism across any `num_threads`.
   */
  ISMResult image_source_model(
      const Vectorf<3> &source,
      const Eigen::Ref<const RowMatrixX3f> &mic_locs, int max_order,
      bool is_hybrid_sim, size_t num_threads = 1) const {
    if (max_order < 0) {
      return ISMResult{};
    }
    if (is_shoebox_) {
      return image_source_shoebox(source, mic_locs, max_order, is_hybrid_sim);
    }
    return image_source_general(source, mic_locs, max_order, is_hybrid_sim,
                                num_threads);
  }

  /*
   * Batch specular path visibility and smooth departure/arrival direction
   * evaluation for dynamic (moving source / receiver) ISM rendering.
   *
   * `wall_seq_data` / `wall_seq_offsets` encode `n_paths` wall reflection
   * sequences in source->mic propagation order (same CSR layout as ISMResult).
   * `src_positions` has shape `(n_paths * n_frames, 3)` (per-path retarded
   * source positions) or `(n_frames, 3)` (shared across paths).
   * `mic_positions` has shape `(n_frames, 3)`.
   */
  PathVisibilityResult check_path_visibility(
      const Eigen::Ref<const RowMatrixX3f> &src_positions,
      const Eigen::Ref<const RowMatrixX3f> &mic_positions,
      const Eigen::Ref<const Eigen::VectorXi> &wall_seq_data,
      const Eigen::Ref<const Eigen::VectorXi> &wall_seq_offsets,
      size_t num_threads = 1) const {
    if (wall_seq_offsets.size() < 1) {
      throw std::invalid_argument(
          "wall_seq_offsets must have length n_paths + 1 (>= 1).");
    }
    const size_t n_paths = static_cast<size_t>(wall_seq_offsets.size() - 1);
    const size_t n_frames = static_cast<size_t>(mic_positions.rows());
    const size_t n_walls = walls_.size();
    if (wall_seq_data.size() >
        static_cast<Eigen::Index>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(
          "wall_seq_data exceeds 32-bit offset limit.");
    }
    const int seq_total = static_cast<int>(wall_seq_data.size());
    if (n_frames > 0 &&
        n_paths > static_cast<size_t>(std::numeric_limits<Eigen::Index>::max()) /
                      n_frames) {
      throw std::overflow_error("n_paths * n_frames exceeds index limit.");
    }
    const size_t total_pf = n_paths * n_frames;

    const bool per_path_src =
        (static_cast<size_t>(src_positions.rows()) == total_pf);
    const bool shared_src =
        (static_cast<size_t>(src_positions.rows()) == n_frames);
    if (n_paths > 0 && n_frames > 0 && !per_path_src && !shared_src) {
      throw std::invalid_argument(
          "src_positions must have shape (n_paths * n_frames, 3) or "
          "(n_frames, 3).");
    }

    if (!src_positions.allFinite()) {
      throw std::invalid_argument(
          "src_positions must contain only finite values.");
    }
    if (!mic_positions.allFinite()) {
      throw std::invalid_argument(
          "mic_positions must contain only finite values.");
    }
    if (wall_seq_offsets(0) != 0 || wall_seq_offsets(n_paths) > seq_total) {
      throw std::invalid_argument("Invalid wall_seq_offsets bounds.");
    }
    for (size_t p = 0; p < n_paths; ++p) {
      const int s0 = wall_seq_offsets(static_cast<Eigen::Index>(p));
      const int s1 = wall_seq_offsets(static_cast<Eigen::Index>(p + 1));
      if (s0 < 0 || s1 < s0 || s1 > seq_total) {
        throw std::invalid_argument("Invalid wall_seq_offsets range.");
      }
      for (int idx = s0; idx < s1; ++idx) {
        const int wi = wall_seq_data(idx);
        if (wi < 0 || static_cast<size_t>(wi) >= n_walls) {
          throw std::invalid_argument(
              "Wall index out of bounds in wall_seq_data.");
        }
      }
    }

    PathVisibilityResult out;
    out.visible.resize(static_cast<Eigen::Index>(n_paths),
                       static_cast<Eigen::Index>(n_frames));
    out.visible.setConstant(false);
    out.src_depart_dirs.resize(static_cast<Eigen::Index>(n_paths * n_frames),
                               3);
    out.src_depart_dirs.setZero();
    out.mic_arrive_dirs.resize(static_cast<Eigen::Index>(n_paths * n_frames),
                               3);
    out.mic_arrive_dirs.setZero();

    if (n_paths == 0 || n_frames == 0) {
      return out;
    }

    auto process_paths = [&](size_t p_begin, size_t p_end) {
      std::vector<Vectorf<3>> imgs;
      for (size_t p = p_begin; p < p_end; ++p) {
        const int s0 = wall_seq_offsets(static_cast<Eigen::Index>(p));
        const int s1 = wall_seq_offsets(static_cast<Eigen::Index>(p + 1));
        const int order = s1 - s0;
        imgs.resize(static_cast<size_t>(order + 1));

        for (size_t j = 0; j < n_frames; ++j) {
          const Eigen::Index flat_idx =
              static_cast<Eigen::Index>(p * n_frames + j);
          const Eigen::Index src_row =
              per_path_src ? flat_idx : static_cast<Eigen::Index>(j);
          const Vectorf<3> src = src_positions.row(src_row).transpose();
          const Vectorf<3> mic =
              mic_positions.row(static_cast<Eigen::Index>(j)).transpose();

          imgs[0] = src;
          bool valid_reflect = true;
          for (int k = 0; k < order; ++k) {
            const int wi = wall_seq_data(s0 + k);
            const int dir_sign = walls_[wi].reflect(imgs[k], imgs[k + 1]);
            if (dir_sign <= 0) {
              valid_reflect = false;
            }
          }

          // Smooth arrival & departure directions even across occlusion fade-out.
          const Vectorf<3> img_to_mic_vec = imgs[order] - mic;
          const float dist = img_to_mic_vec.norm();
          const Vectorf<3> mic_dir =
              (dist > libroom_eps) ? Vectorf<3>(img_to_mic_vec / dist)
                                   : Vectorf<3>::Zero();
          out.mic_arrive_dirs.row(flat_idx) = mic_dir.transpose();

          // Reflect mic_dir backwards through w_{order-1}..w_0 and negate to get
          // the smooth unit departure vector leaving `src`.
          Vectorf<3> back_dir = mic_dir;
          for (int k = order - 1; k >= 0; --k) {
            const Wall &w = walls_[wall_seq_data(s0 + k)];
            back_dir = back_dir - 2.f * back_dir.dot(w.normal) * w.normal;
          }
          const Vectorf<3> smooth_src_dir = -back_dir;

          bool vis = valid_reflect && (dist > libroom_eps);
          Vectorf<3> curr = mic;
          if (vis) {
            for (int k = order - 1; k >= 0; --k) {
              const Wall &w = walls_[wall_seq_data(s0 + k)];
              Vectorf<3> hit;
              if (w.intersection(curr, imgs[k + 1], hit) < 0) {
                vis = false;
                break;
              }
              if (is_segment_obstructed_bvh(curr, hit)) {
                vis = false;
                break;
              }
              curr = hit;
            }
          }
          if (vis && is_segment_obstructed_bvh(curr, imgs[0])) {
            vis = false;
          }

          out.visible(static_cast<Eigen::Index>(p),
                      static_cast<Eigen::Index>(j)) = vis;
          if (vis) {
            const Vectorf<3> leg = curr - imgs[0];
            const float leg_n = leg.norm();
            const Vectorf<3> dep_dir =
                (leg_n > libroom_eps) ? Vectorf<3>(leg / leg_n)
                                      : smooth_src_dir;
            out.src_depart_dirs.row(flat_idx) = dep_dir.transpose();
          } else {
            out.src_depart_dirs.row(flat_idx) = smooth_src_dir.transpose();
          }
        }
      }
    };

    const size_t max_threads = std::max<size_t>(1, num_threads);
    const size_t n_workers =
        (max_threads > 1 && n_paths > 1 && n_paths * n_frames >= 256)
            ? std::min(max_threads, n_paths)
            : 1;

    if (n_workers == 1) {
      process_paths(0, n_paths);
      return out;
    }

    const size_t block = (n_paths + n_workers - 1) / n_workers;
    std::exception_ptr first_exc = nullptr;
    std::mutex exc_mutex;
    auto run_worker = [&](size_t p0, size_t p1) {
      try {
        process_paths(p0, p1);
      } catch (...) {
        std::lock_guard<std::mutex> lock(exc_mutex);
        if (!first_exc) first_exc = std::current_exception();
      }
    };

    {
      std::vector<std::thread> threads;
      threads.reserve(n_workers - 1);
      detail::ThreadJoinGuard guard(threads);
      for (size_t t = 1; t < n_workers; ++t) {
        const size_t p0 = t * block;
        if (p0 >= n_paths) break;
        const size_t p1 = std::min(p0 + block, n_paths);
        threads.emplace_back(run_worker, p0, p1);
      }
      run_worker(0, std::min(block, n_paths));
    }
    if (first_exc) {
      std::rethrow_exception(first_exc);
    }
    return out;
  }

  /*
   * Stateless, thread-safe Ray Tracing with explicit ray directions and
   * per-band energies.
   * - unit_vectors: shape (n_rays, 3)
   * - energies: shape (n_rays, n_bands) or (n_rays, 1)
   */
  RTResult ray_tracing(
      const Vectorf<3> &source_pos, const std::vector<MicSpec3D> &mics,
      const Eigen::Ref<const RowMatrixX3f> &unit_vectors,
      const Eigen::Ref<const RowMatrixXf> &energies,
      const RTParams &params, size_t num_threads = 1,
      std::uint64_t seed = 0) const {
    if (!source_pos.allFinite()) {
      throw std::invalid_argument("source_pos must be finite.");
    }
    if (unit_vectors.rows() != energies.rows()) {
      throw std::invalid_argument(
          "Error: unit_vectors and energies must have the same number of "
          "rows.");
    }
    if (energies.cols() != 1 &&
        static_cast<size_t>(energies.cols()) != n_bands_) {
      throw std::invalid_argument(
          "Error: energies columns must be 1 or match Geometry.n_bands.");
    }

    const size_t n_rays = static_cast<size_t>(unit_vectors.rows());
    const float energy_0 =
        (n_rays > 0) ? (constants::ENERGY_0 / static_cast<float>(n_rays)) : 0.f;
    const bool broadcast_e = (energies.cols() == 1 && n_bands_ > 1);

    return run_parallel_rays(
        mics, n_rays, params, num_threads, seed,
        [&](size_t r, std::mt19937_64 &engine, MicHistograms &hists,
            detail::ChunkHitBuffer *chunk_buf, detail::RayScratch &scratch) {
          const Vectorf<3> dir = unit_vectors.row(r);
          if (broadcast_e) {
            scratch.ray_energy.setConstant(energy_0 * energies(r, 0));
          } else {
            scratch.ray_energy = energy_0 * energies.row(r).transpose().array();
          }
          simul_ray_impl(dir, source_pos, scratch.ray_energy, mics, params,
                         engine, hists, chunk_buf, scratch);
        });
  }

  /*
   * Stateless, thread-safe Ray Tracing for an omnidirectional source using
   * Fibonacci spherical sampling of `n_rays` rays.
   */
  RTResult ray_tracing(const Vectorf<3> &source_pos,
                       const std::vector<MicSpec3D> &mics, size_t n_rays,
                       const RTParams &params, size_t num_threads = 1,
                       std::uint64_t seed = 0) const {
    if (!source_pos.allFinite()) {
      throw std::invalid_argument("source_pos must be finite.");
    }
    const float energy_value =
        (n_rays > 0) ? (constants::ENERGY_0 / static_cast<float>(n_rays)) : 0.f;
    const Eigen::ArrayXf energy_0 =
        Eigen::ArrayXf::Ones(static_cast<Eigen::Index>(n_bands_)) *
        energy_value;
    const float offset =
        (n_rays > 0) ? (2.f / static_cast<float>(n_rays)) : 0.f;
    const float increment = constants::PI * (3.f - std::sqrt(5.f));

    return run_parallel_rays(
        mics, n_rays, params, num_threads, seed,
        [&](size_t i, std::mt19937_64 &engine, MicHistograms &hists,
            detail::ChunkHitBuffer *chunk_buf, detail::RayScratch &scratch) {
          const float z =
              (static_cast<float>(i) * offset - 1.f) + offset * 0.5f;
          const float rho = std::sqrt(std::max(0.f, 1.f - z * z));
          const float phi = static_cast<float>(i) * increment;
          const Vectorf<3> dir(std::cos(phi) * rho, std::sin(phi) * rho, z);
          simul_ray_impl(dir, source_pos, energy_0, mics, params, engine, hists,
                         chunk_buf, scratch);
        });
  }

 private:
  std::vector<Wall> walls_;
  bool is_convex_ = false;
  bool is_shoebox_ = false;
  Vectorf<3> shoebox_size_;
  Eigen::Array<float, Eigen::Dynamic, 6> shoebox_absorption_;
  Eigen::Array<float, Eigen::Dynamic, 6> shoebox_scattering_;
  size_t n_bands_ = 1;
  Vectorf<3> bbox_min_ = Vectorf<3>::Zero();
  Vectorf<3> bbox_max_ = Vectorf<3>::Zero();
  float max_dist_ = 0.f;
  MeshBVH mesh_bvh_;

  struct MarginalMicHist {
    int n_bands = 1;
    int n_dirs = 1;
    Eigen::Index max_nonzero_bin = -1;
    Eigen::ArrayXXf band_hist;  // column-major: (n_bands, cap_cols)
    Eigen::ArrayXXf dir_hist;   // column-major: (n_dirs, cap_cols) if n_dirs > 1

    MarginalMicHist() = default;
    MarginalMicHist(int _n_bands, int _n_dirs, int init_cols)
        : n_bands(_n_bands), n_dirs(_n_dirs) {
      const Eigen::Index c = std::max<Eigen::Index>(0, init_cols);
      band_hist = Eigen::ArrayXXf::Zero(n_bands, c);
      if (n_dirs > 1) {
        dir_hist = Eigen::ArrayXXf::Zero(n_dirs, c);
      }
    }

    void ensure_col(Eigen::Index col) {
      if (col < band_hist.cols()) return;
      const size_t new_cols = get_new_size(
          static_cast<size_t>(col), static_cast<size_t>(band_hist.cols()));
      const Eigen::Index old_cols = band_hist.cols();
      const Eigen::Index nc = static_cast<Eigen::Index>(new_cols);
      band_hist.conservativeResize(Eigen::NoChange, nc);
      band_hist.rightCols(nc - old_cols).setZero();
      if (n_dirs > 1) {
        dir_hist.conservativeResize(Eigen::NoChange, nc);
        dir_hist.rightCols(nc - old_cols).setZero();
      }
    }

    void log_hit(int dir_idx, Eigen::Index col, const float *val,
                 Eigen::Index nb) {
      static_assert(!Eigen::ArrayXXf::IsRowMajor,
                    "MarginalMicHist assumes column-major Eigen storage");
      if (col < 0 || nb <= 0) return;
      ensure_col(col);
      float *b_dst = band_hist.data() + col * band_hist.rows();
      float total = 0.f;
      for (Eigen::Index b = 0; b < nb; ++b) {
        const float v = val[b];
        b_dst[b] += v;
        total += v;
      }
      if (n_dirs > 1 && dir_idx >= 0 && dir_idx < n_dirs) {
        dir_hist.data()[col * dir_hist.rows() + dir_idx] += total;
      }
      if (total != 0.f && col > max_nonzero_bin) {
        max_nonzero_bin = col;
      }
    }
  };

  using MicHistograms = std::vector<MarginalMicHist>;

  void make_shoebox_walls(
      const Vectorf<3> &rs,
      const Eigen::Array<float, Eigen::Dynamic, 6> &abs,
      const Eigen::Array<float, Eigen::Dynamic, 6> &scat) {
    Eigen::Matrix<float, 3, Eigen::Dynamic> corners(3, 4);

    corners << 0.f, 0.f, 0.f, 0.f, rs[1], 0.f, 0.f, rs[1], 0.f, 0.f, rs[2],
        rs[2];
    walls_.push_back(Wall(corners, abs.col(0), scat.col(0), "west"));

    corners << rs[0], rs[0], rs[0], rs[0], 0.f, rs[1], rs[1], 0.f, 0.f, 0.f,
        rs[2], rs[2];
    walls_.push_back(Wall(corners, abs.col(1), scat.col(1), "east"));

    corners << 0.f, rs[0], rs[0], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, rs[2],
        rs[2];
    walls_.push_back(Wall(corners, abs.col(2), scat.col(2), "south"));

    corners << rs[0], 0.f, 0.f, rs[0], rs[1], rs[1], rs[1], rs[1], 0.f, 0.f,
        rs[2], rs[2];
    walls_.push_back(Wall(corners, abs.col(3), scat.col(3), "north"));

    corners << rs[0], 0.f, 0.f, rs[0], 0.f, 0.f, rs[1], rs[1], 0.f, 0.f, 0.f,
        0.f;
    walls_.push_back(Wall(corners, abs.col(4), scat.col(4), "floor"));

    corners << rs[0], rs[0], 0.f, 0.f, 0.f, rs[1], rs[1], 0.f, rs[2], rs[2],
        rs[2], rs[2];
    walls_.push_back(Wall(corners, abs.col(5), scat.col(5), "ceiling"));
  }

  void compute_bounds() {
    const tinybvh::bvhvec3 bmin = mesh_bvh_.bvh.aabbMin;
    const tinybvh::bvhvec3 bmax = mesh_bvh_.bvh.aabbMax;
    bbox_min_ = Vectorf<3>(bmin.x, bmin.y, bmin.z);
    bbox_max_ = Vectorf<3>(bmax.x, bmax.y, bmax.z);
    max_dist_ = (bbox_max_ - bbox_min_).norm() + 1.f;
  }

  // ---- BVH and ShoeBox intersection helpers (all strictly const) ----

  std::tuple<Vectorf<3>, int, float> intersect_ray_bvh(
      const Vectorf<3> &origin, const Vectorf<3> &unit_dir, float max_t) const {
    Vectorf<3> hit_pos = Vectorf<3>::Zero();
    const float eps = libroom_eps;
    if (max_t <= eps) {
      return std::make_tuple(hit_pos, -1, max_t);
    }

    const float t_span = max_t - eps;
    tinybvh::Ray ray(
        tinybvh::bvhvec3(origin[0] + eps * unit_dir[0],
                         origin[1] + eps * unit_dir[1],
                         origin[2] + eps * unit_dir[2]),
        tinybvh::bvhvec3(unit_dir[0], unit_dir[1], unit_dir[2]), t_span);

    mesh_bvh_.bvh.Intersect(ray);
    if (ray.hit.t < t_span) {
      const int wall_idx = mesh_bvh_.face_to_wall(ray.hit.prim);
      float actual_t = ray.hit.t + eps;
      const Wall &w = walls_[wall_idx];
      const float denom = unit_dir.dot(w.normal);
      if (std::abs(denom) > 1e-12f) {
        const float plane_t = (w.origin - origin).dot(w.normal) / denom;
        if (plane_t > eps && plane_t <= max_t) {
          actual_t = plane_t;
        }
      }
      hit_pos = origin + actual_t * unit_dir;
      return std::make_tuple(hit_pos, wall_idx, (hit_pos - origin).norm());
    }

    return std::make_tuple(hit_pos, -1, max_t);
  }

  bool is_segment_obstructed_bvh(const Vectorf<3> &start,
                                 const Vectorf<3> &end) const {
    if (is_convex_) return false;

    const float eps = libroom_eps;
    const Vectorf<3> delta = end - start;
    const float seg_len = delta.norm();
    if (seg_len <= 2.f * eps) return false;

    const Vectorf<3> unit_dir = delta / seg_len;
    const tinybvh::Ray ray(
        tinybvh::bvhvec3(start[0] + eps * unit_dir[0],
                         start[1] + eps * unit_dir[1],
                         start[2] + eps * unit_dir[2]),
        tinybvh::bvhvec3(unit_dir[0], unit_dir[1], unit_dir[2]),
        seg_len - 2.f * eps);

    return mesh_bvh_.bvh.IsOccluded(ray);
  }

  std::tuple<Vectorf<3>, int, float> intersect_ray_shoebox(
      const Vectorf<3> &start, const Vectorf<3> &unit_dir) const {
    Vectorf<3> hit_pos = Vectorf<3>::Zero();
    float best_t = std::numeric_limits<float>::infinity();
    int best_wall = -1;
    size_t best_axis = 0;
    bool best_pos = false;

    for (size_t d = 0; d < 3; ++d) {
      const float dir_d = unit_dir[d];
      const float abs_dir_d = std::abs(dir_d);
      if (abs_dir_d < libroom_eps) continue;

      const bool pos = dir_d > 0.f;
      const float dist_plane = pos ? (shoebox_size_[d] - start[d]) : start[d];
      if (dist_plane < libroom_eps) continue;

      const float t = dist_plane / abs_dir_d;
      if (t < best_t) {
        best_t = t;
        best_axis = d;
        best_pos = pos;
        best_wall = 2 * static_cast<int>(d) + (pos ? 1 : 0);
      }
    }

    if (best_wall >= 0) {
      hit_pos = start + best_t * unit_dir;
      hit_pos[best_axis] = best_pos ? shoebox_size_[best_axis] : 0.f;
      for (size_t d = 0; d < 3; ++d) {
        if (d == best_axis) continue;
        if (hit_pos[d] < -libroom_eps ||
            hit_pos[d] > shoebox_size_[d] + libroom_eps) {
          return std::make_tuple(Vectorf<3>::Zero(), -1, max_dist_);
        }
      }
      return std::make_tuple(hit_pos, best_wall, best_t);
    }

    return std::make_tuple(hit_pos, -1, max_dist_);
  }

  // ---- Stateless Image Source Model internals ----

  bool is_visible_dfs(const Vectorf<3> &p, const ImageSource &is,
                      Vectorf<3> &source_direction) const {
    if (is.parent != nullptr) {
      Vectorf<3> intersection;
      const int wall_id = is.gen_wall;
      const int ret = walls_[wall_id].intersection(p, is.loc, intersection);
      if (ret < 0) return false;
      if (is_segment_obstructed_bvh(p, intersection)) return false;
      return is_visible_dfs(intersection, *(is.parent), source_direction);
    }

    if (is_segment_obstructed_bvh(p, is.loc)) return false;
    source_direction = (p - is.loc).normalized();
    return true;
  }

  void image_sources_dfs(
      ImageSource &is, int max_order, bool is_hybrid_sim,
      const Eigen::Ref<const RowMatrixX3f> &mic_locs,
      std::vector<ImageSource> &visible_sources,
      std::vector<int> &wall_seq_data,
      std::vector<int> &wall_seq_offsets) const {
    const size_t n_mics = static_cast<size_t>(mic_locs.rows());
    bool any_visible = false;
    for (size_t m = 0; m < n_mics; ++m) {
      const Vectorf<3> mic_loc = mic_locs.row(m).transpose();
      const bool vis = is_visible_dfs(mic_loc, is, is.source_direction[m]);
      if (!vis) {
        is.source_direction[m].setZero();
      }
      is.visible_mics.coeffRef(static_cast<Eigen::Index>(m)) = vis;
      any_visible |= vis;
    }

    if (any_visible) {
      visible_sources.push_back(is);
      visible_sources.back().parent = nullptr;
      const size_t start = wall_seq_data.size();
      for (const ImageSource *cur = &is; cur->parent != nullptr;
           cur = cur->parent) {
        wall_seq_data.push_back(cur->gen_wall);
      }
      if (wall_seq_data.size() >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "ISM wall_seq_data exceeds 32-bit offset limit.");
      }
      std::reverse(wall_seq_data.begin() + static_cast<std::ptrdiff_t>(start),
                   wall_seq_data.end());
      wall_seq_offsets.push_back(static_cast<int>(wall_seq_data.size()));
    }

    if (max_order == 0) return;

    ImageSource new_is(n_bands_, n_mics);
    for (size_t wi = 0; wi < walls_.size(); ++wi) {
      const int dir = walls_[wi].reflect(is.loc, new_is.loc);
      if (dir <= 0) continue;

      new_is.attenuation = is.attenuation * walls_[wi].get_transmission();
      if (walls_[wi].scatter.maxCoeff() > 0.f && is_hybrid_sim) {
        new_is.attenuation *= (1.f - walls_[wi].scatter).sqrt();
      }
      new_is.order = is.order + 1;
      new_is.gen_wall = static_cast<int>(wi);
      new_is.parent = &is;

      image_sources_dfs(new_is, max_order - 1, is_hybrid_sim, mic_locs,
                        visible_sources, wall_seq_data, wall_seq_offsets);
    }
  }

  ISMResult image_source_general(
      const Vectorf<3> &source,
      const Eigen::Ref<const RowMatrixX3f> &mic_locs, int max_order,
      bool is_hybrid_sim, size_t num_threads = 1) const {
    const size_t n_mics = static_cast<size_t>(mic_locs.rows());
    if (n_mics == 0) {
      return ISMResult{};
    }
    const size_t n_walls = walls_.size();
    std::vector<ImageSource> visible_sources;
    std::vector<int> wall_seq_data;
    std::vector<int> wall_seq_offsets;
    wall_seq_offsets.push_back(0);
    ImageSource real_source(source, n_bands_, n_mics);

    // Parallelize across independent first-order wall subtrees when there is
    // enough candidate reflection work to amortize thread creation.
    bool use_parallel = false;
    if (num_threads > 1 && max_order >= 1 && n_walls >= 2) {
      size_t est = n_mics;
      for (int o = 0; o < max_order && est < 2048; ++o) {
        if (est >= (2048 + n_walls - 1) / n_walls) {
          est = 2048;
          break;
        }
        est *= n_walls;
      }
      use_parallel = (est >= 2048);
    }

    if (!use_parallel) {
      image_sources_dfs(real_source, max_order, is_hybrid_sim, mic_locs,
                        visible_sources, wall_seq_data, wall_seq_offsets);
    } else {
      // Depth-0 (direct path) visibility check on the main thread.
      image_sources_dfs(real_source, 0, is_hybrid_sim, mic_locs,
                        visible_sources, wall_seq_data, wall_seq_offsets);

      struct SubtreeResult {
        std::vector<ImageSource> visible_sources;
        std::vector<int> wall_seq_data;
        std::vector<int> wall_seq_offsets;
      };
      std::vector<SubtreeResult> subtrees(n_walls);

      const size_t n_workers = std::min(num_threads, n_walls);
      std::atomic<size_t> next_wall{0};
      std::atomic<bool> abort_flag{false};
      std::exception_ptr first_exc = nullptr;
      std::mutex exc_mutex;

      auto run_worker = [&]() {
        try {
          // Local copy of the depth-0 root so parent pointers stay strictly
          // thread-local and read-only during DFS; hoist `child` to reuse
          // buffers across walls.
          ImageSource root_copy = real_source;
          root_copy.parent = nullptr;
          ImageSource child(n_bands_, n_mics);
          child.order = 1;
          child.parent = &root_copy;
          while (!abort_flag.load(std::memory_order_relaxed)) {
            const size_t k =
                next_wall.fetch_add(1, std::memory_order_relaxed);
            if (k >= n_walls) break;
            // Dispatch in reverse order so large floor/ceiling walls (appended
            // last by from_floorplan) start early; results still merge in
            // strict 0 .. n_walls - 1 order for bit-for-bit determinism.
            const size_t wi = n_walls - 1 - k;

            const int dir = walls_[wi].reflect(root_copy.loc, child.loc);
            if (dir <= 0) continue;

            child.attenuation =
                root_copy.attenuation * walls_[wi].get_transmission();
            if (walls_[wi].scatter.maxCoeff() > 0.f && is_hybrid_sim) {
              child.attenuation *= (1.f - walls_[wi].scatter).sqrt();
            }
            child.gen_wall = static_cast<int>(wi);

            // Accumulate into a thread-local buffer to avoid false sharing on
            // adjacent `subtrees[wi]` entries, then move once per wall.
            SubtreeResult local_st;
            local_st.wall_seq_offsets.push_back(0);
            image_sources_dfs(child, max_order - 1, is_hybrid_sim, mic_locs,
                              local_st.visible_sources, local_st.wall_seq_data,
                              local_st.wall_seq_offsets);
            subtrees[wi] = std::move(local_st);
          }
        } catch (...) {
          abort_flag.store(true, std::memory_order_relaxed);
          std::lock_guard<std::mutex> lock(exc_mutex);
          if (!first_exc) first_exc = std::current_exception();
        }
      };

      {
        std::vector<std::thread> threads;
        threads.reserve(n_workers - 1);
        detail::ThreadJoinGuard guard(threads);
        try {
          for (size_t t = 1; t < n_workers; ++t) {
            threads.emplace_back(run_worker);
          }
        } catch (...) {
          abort_flag.store(true, std::memory_order_relaxed);
          throw;
        }
        run_worker();
      }

      if (first_exc) std::rethrow_exception(first_exc);

      // Deterministic merge in strict ascending wall order wi = 0 .. n_walls-1.
      size_t total_vis = visible_sources.size();
      size_t total_seq = wall_seq_data.size();
      for (const auto &st : subtrees) {
        total_vis += st.visible_sources.size();
        total_seq += st.wall_seq_data.size();
      }
      if (total_seq >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "ISM wall_seq_data exceeds 32-bit offset limit.");
      }
      visible_sources.reserve(total_vis);
      wall_seq_data.reserve(total_seq);
      wall_seq_offsets.reserve(total_vis + 1);
      for (auto &st : subtrees) {
        if (st.visible_sources.empty()) continue;
        const int base_off = static_cast<int>(wall_seq_data.size());
        for (auto &src_i : st.visible_sources) {
          visible_sources.push_back(std::move(src_i));
        }
        wall_seq_data.insert(wall_seq_data.end(), st.wall_seq_data.begin(),
                             st.wall_seq_data.end());
        for (size_t k = 1; k < st.wall_seq_offsets.size(); ++k) {
          wall_seq_offsets.push_back(base_off + st.wall_seq_offsets[k]);
        }
      }
    }

    ISMResult res;
    const size_t n_sources = visible_sources.size();
    res.n_images = static_cast<int>(n_sources);
    if (n_sources == 0) {
      return res;
    }

    res.images.resize(3, n_sources);
    res.orders.resize(n_sources);
    res.orders_xyz.setZero(3, n_sources);
    res.gen_walls.resize(n_sources);
    res.attenuations.resize(n_bands_, n_sources);
    res.visible_mics.resize(n_mics, n_sources);
    res.source_directions.resize(3, n_mics * n_sources);
    if (!wall_seq_data.empty()) {
      res.wall_seq_data = Eigen::Map<const Eigen::VectorXi>(
          wall_seq_data.data(), static_cast<Eigen::Index>(wall_seq_data.size()));
    } else {
      res.wall_seq_data.resize(0);
    }
    res.wall_seq_offsets = Eigen::Map<const Eigen::VectorXi>(
        wall_seq_offsets.data(),
        static_cast<Eigen::Index>(wall_seq_offsets.size()));

    // Match Room::fill_sources() ordering (which popped a LIFO stack from
    // index n_sources - 1 down to 0, yielding push order 0 .. n_sources - 1).
    for (size_t i = 0; i < n_sources; ++i) {
      const ImageSource &src_i = visible_sources[i];
      res.images.col(i) = src_i.loc;
      res.gen_walls.coeffRef(i) = src_i.gen_wall;
      res.orders.coeffRef(i) = src_i.order;
      res.attenuations.col(i) = src_i.attenuation;
      res.visible_mics.col(i) = src_i.visible_mics;
      for (size_t m = 0; m < n_mics; ++m) {
        res.source_directions.col(i * n_mics + m) = src_i.source_direction[m];
      }
    }
    return res;
  }

  ISMResult image_source_shoebox(
      const Vectorf<3> &source,
      const Eigen::Ref<const RowMatrixX3f> &mic_locs, int max_order,
      bool is_hybrid_sim) const {
    ISMResult res;
    const size_t n_image_sources =
        number_image_sources_3(static_cast<size_t>(max_order));
    if (n_image_sources == 0) return res;

    const int max_wall_pwr = (max_order + 1) / 2;
    std::vector<Eigen::ArrayXXf> transmission_pwr(
        static_cast<size_t>(max_wall_pwr + 1), Eigen::ArrayXXf(n_bands_, 6));

    transmission_pwr[0].setOnes();
    if (max_wall_pwr > 0) {
      transmission_pwr[1] = (1.f - shoebox_absorption_).sqrt();
      if (shoebox_scattering_.maxCoeff() > 0.f && is_hybrid_sim) {
        transmission_pwr[1] *= (1.f - shoebox_scattering_).sqrt();
      }
    }
    for (int i = 2; i <= max_wall_pwr; ++i) {
      transmission_pwr[i] = transmission_pwr[i - 1] * transmission_pwr[1];
    }

    const int table_len = 2 * max_order + 1;
    std::array<std::vector<float>, 3> axis_pos;
    std::array<std::vector<float>, 3> axis_sign;
    std::array<Eigen::ArrayXXf, 3> axis_att;

    for (size_t d = 0; d < 3; ++d) {
      axis_pos[d].resize(table_len);
      axis_sign[d].resize(table_len);
      axis_att[d].resize(n_bands_, table_len);
      const float L = shoebox_size_.coeff(d);
      const float s = source.coeff(d);
      for (int p = -max_order; p <= max_order; ++p) {
        const int ti = p + max_order;
        const int abs_p = std::abs(p);
        const bool odd = (abs_p & 1) != 0;
        axis_pos[d][ti] = p * L + (odd ? (L - s) : s);
        axis_sign[d][ti] = odd ? 1.f : -1.f;

        int p1 = 0, p2 = 0;
        if (p > 0) {
          p1 = p / 2;
          p2 = (p + 1) / 2;
        } else if (p < 0) {
          p1 = std::abs((p - 1) / 2);
          p2 = std::abs(p / 2);
        }
        axis_att[d].col(ti) = transmission_pwr[p1].col(2 * d) *
                              transmission_pwr[p2].col(2 * d + 1);
      }
    }

    const size_t n_mics = static_cast<size_t>(mic_locs.rows());
    res.n_images = static_cast<int>(n_image_sources);
    res.images.resize(3, n_image_sources);
    res.orders.resize(n_image_sources);
    res.orders_xyz.resize(3, n_image_sources);
    res.gen_walls.setConstant(n_image_sources, -1);
    res.attenuations.resize(n_bands_, n_image_sources);
    res.visible_mics.setOnes(n_mics, n_image_sources);
    res.source_directions.resize(3, n_mics * n_image_sources);

    std::vector<float> mic_x(n_mics), mic_y(n_mics), mic_z(n_mics);
    for (size_t m = 0; m < n_mics; ++m) {
      mic_x[m] = mic_locs(m, 0);
      mic_y[m] = mic_locs(m, 1);
      mic_z[m] = mic_locs(m, 2);
    }
    std::vector<float> dy_mic(n_mics), dz_mic(n_mics), dyz_sq(n_mics);

    Eigen::ArrayXf att_yz(n_bands_);
    float *src_ptr = res.images.data();
    int *ord_ptr = res.orders.data();
    int *oxyz_ptr = res.orders_xyz.data();
    float *att_ptr = res.attenuations.data();
    float *dir_ptr = res.source_directions.data();

    size_t idx = 0;
    for (int pz = -max_order; pz <= max_order; ++pz) {
      const int abs_z = std::abs(pz);
      const int iz = pz + max_order;
      const float loc_z = axis_pos[2][iz];
      const float sign_z = axis_sign[2][iz];
      for (size_t m = 0; m < n_mics; ++m) {
        dz_mic[m] = sign_z * (loc_z - mic_z[m]);
      }

      const int y_max = max_order - abs_z;
      for (int py = -y_max; py <= y_max; ++py) {
        const int abs_y = std::abs(py);
        const int iy = py + max_order;
        const float loc_y = axis_pos[1][iy];
        const float sign_y = axis_sign[1][iy];
        const int ord_yz = abs_z + abs_y;

        att_yz = axis_att[1].col(iy) * axis_att[2].col(iz);
        for (size_t m = 0; m < n_mics; ++m) {
          const float dy = sign_y * (loc_y - mic_y[m]);
          dy_mic[m] = dy;
          dyz_sq[m] = dy * dy + dz_mic[m] * dz_mic[m];
        }

        const int x_max = y_max - abs_y;
        for (int px = -x_max; px <= x_max; ++px) {
          const int ix = px + max_order;
          const float loc_x = axis_pos[0][ix];
          const float sign_x = axis_sign[0][ix];

          float *s_col = src_ptr + idx * 3;
          int *o_col = oxyz_ptr + idx * 3;
          s_col[0] = loc_x;
          s_col[1] = loc_y;
          s_col[2] = loc_z;
          o_col[0] = px;
          o_col[1] = py;
          o_col[2] = pz;
          ord_ptr[idx] = ord_yz + std::abs(px);

          const float *ax_col = axis_att[0].data() + ix * n_bands_;
          const float *ayz_ptr = att_yz.data();
          float *a_dst = att_ptr + idx * n_bands_;
          for (size_t b = 0; b < n_bands_; ++b) {
            a_dst[b] = ayz_ptr[b] * ax_col[b];
          }

          float *d_base = dir_ptr + (idx * n_mics) * 3;
          for (size_t m = 0; m < n_mics; ++m) {
            const float dx = sign_x * (loc_x - mic_x[m]);
            const float n2 = dx * dx + dyz_sq[m];
            const float inv_n = (n2 > 0.f) ? (1.f / std::sqrt(n2)) : 0.f;
            float *d_col = d_base + m * 3;
            d_col[0] = dx * inv_n;
            d_col[1] = dy_mic[m] * inv_n;
            d_col[2] = dz_mic[m] * inv_n;
          }

          ++idx;
        }
      }
    }

    return res;
  }

  // ---- Stateless Ray Tracing internals ----

  static void log_to_hist(size_t mic_idx, const MicSpec3D &mic,
                          float hist_resolution, float distance,
                          const Eigen::ArrayXf &energy, const Vectorf<3> &origin,
                          MicHistograms &hists,
                          detail::ChunkHitBuffer *chunk_buf) {
    const size_t dist_bin_index = static_cast<size_t>(distance / hist_resolution);
    const int dir_index = mic.get_dir_bin(origin);
    if (chunk_buf != nullptr) {
      chunk_buf->push(mic_idx, dir_index, dist_bin_index, energy);
    } else {
      hists[mic_idx].log_hit(dir_index, static_cast<Eigen::Index>(dist_bin_index),
                             energy.data(), energy.size());
    }
  }

  bool scat_ray_impl(const Eigen::ArrayXf &transmitted, const Wall &wall,
                     const Vectorf<3> &prev_last_hit,
                     const Vectorf<3> &hit_point, float travel_dist,
                     const std::vector<MicSpec3D> &mics, const RTParams &params,
                     MicHistograms &hists, detail::ChunkHitBuffer *chunk_buf,
                     detail::RayScratch &scratch) const {
    const float distance_thres = params.time_thres * params.sound_speed;
    const float hist_resolution = params.hist_bin_size * params.sound_speed;
    const double mic_radius_sq =
        static_cast<double>(params.receiver_radius) * params.receiver_radius;
    const int prev_side = is_shoebox_ ? 0 : wall.side(prev_last_hit);

    bool ret = true;
    for (size_t k = 0; k < mics.size(); ++k) {
      const Vectorf<3> &mic_pos = mics[k].loc;
      const Vectorf<3> hit_point_to_mic = mic_pos - hit_point;
      const double h_sq = static_cast<double>(hit_point_to_mic.squaredNorm());
      const float hop_dist = static_cast<float>(std::sqrt(h_sq));
      const float travel_dist_at_mic = travel_dist + hop_dist;
      if (travel_dist_at_mic >= distance_thres) {
        ret = false;
        continue;
      }

      if (!is_shoebox_ && wall.side(mic_pos) != prev_side) {
        ret = false;
        continue;
      }

      if (!is_shoebox_ && is_segment_obstructed_bvh(hit_point, mic_pos)) {
        ret = false;
        continue;
      }

      // Rationalize 1 - sqrt(1 - u) = u / (1 + sqrt(1 - u)) to avoid
      // catastrophic cancellation and underflow at large r / small radius.
      const double u_equal = mic_radius_sq / std::max(mic_radius_sq, h_sq);
      const float p_hit_equal =
          static_cast<float>(u_equal / (1.0 + std::sqrt(1.0 - u_equal)));
      const float p_lambert =
          (hop_dist > libroom_eps)
              ? (2.f * std::abs(hit_point_to_mic.dot(wall.normal)) / hop_dist)
              : 0.f;
      const float geom_factor = p_hit_equal * p_lambert;
      scratch.scat_trans = (wall.scatter * transmitted) * geom_factor;

      if (scratch.scat_trans.maxCoeff() > 0.f &&
          travel_dist_at_mic > libroom_eps) {
        // Ref: D. Schroeder, "Physically based real-time auralization of
        // interactive virtual environments", section 5.4, eq. 5.54.
        const double r_sq =
            static_cast<double>(travel_dist_at_mic) * travel_dist_at_mic;
        const double u_hit = mic_radius_sq / std::max(mic_radius_sq, r_sq);
        const double p_hit = u_hit / (1.0 + std::sqrt(1.0 - u_hit));
        const float inv_norm = static_cast<float>(1.0 / (r_sq * p_hit));
        scratch.energy = scratch.scat_trans * inv_norm;
        log_to_hist(k, mics[k], hist_resolution, travel_dist_at_mic,
                    scratch.energy, hit_point, hists, chunk_buf);
      } else {
        ret = false;
      }
    }

    return ret;
  }

  void simul_ray_impl(const Vectorf<3> &ray_direction,
                      const Vectorf<3> &source_pos,
                      const Eigen::ArrayXf &energy_0,
                      const std::vector<MicSpec3D> &mics,
                      const RTParams &params, std::mt19937_64 &rng_engine,
                      MicHistograms &hists, detail::ChunkHitBuffer *chunk_buf,
                      detail::RayScratch &scratch) const {
    Vectorf<3> start = source_pos;
    Vectorf<3> dir = ray_direction;
    int next_wall_index = 0;

    const float max_e0 = energy_0.maxCoeff();
    if (!std::isfinite(max_e0) || max_e0 <= 0.f) {
      return;
    }

    scratch.transmitted = energy_0;
    scratch.specular_part.setOnes();
    float travel_dist = 0.f;
    int specular_counter = 0;

    const float e_thres = max_e0 * params.energy_thres;
    const float distance_thres = params.time_thres * params.sound_speed;
    const float hist_resolution = params.hist_bin_size * params.sound_speed;
    const double mic_radius_sq =
        static_cast<double>(params.receiver_radius) * params.receiver_radius;
    const float mic_radius_eps = params.receiver_radius + libroom_eps;
    const float mic_radius_eps_sq = mic_radius_eps * mic_radius_eps;

    Vectorf<3> hit_point;

    while (true) {
      float hit_distance = 0.f;
      if (is_shoebox_) {
        std::tie(hit_point, next_wall_index, hit_distance) =
            intersect_ray_shoebox(start, dir);
      } else {
        std::tie(hit_point, next_wall_index, hit_distance) =
            intersect_ray_bvh(start, dir, max_dist_);
      }

      if (next_wall_index == -1) break;

      const Wall &wall = walls_[next_wall_index];

      if (!(params.is_hybrid_sim && specular_counter <= params.ism_order) &&
          scratch.specular_part.maxCoeff() > 0.f) {
        for (size_t k = 0; k < mics.size(); ++k) {
          const Vectorf<3> to_mic = mics[k].loc - start;
          const float impact_distance = to_mic.dot(dir);

          const bool impacts = -libroom_eps < impact_distance &&
                               impact_distance < hit_distance + libroom_eps;

          if (impacts && (to_mic - dir * impact_distance).squaredNorm() <
                             mic_radius_eps_sq) {
            const float distance = fabsf(impact_distance);
            const float travel_dist_at_mic = travel_dist + distance;
            if (travel_dist_at_mic <= libroom_eps) {
              continue;
            }

            const double r_sq =
                static_cast<double>(travel_dist_at_mic) * travel_dist_at_mic;
            const double u_hit = mic_radius_sq / std::max(mic_radius_sq, r_sq);
            const double p_hit = u_hit / (1.0 + std::sqrt(1.0 - u_hit));
            scratch.energy = scratch.transmitted * scratch.specular_part *
                             static_cast<float>(1.0 / (r_sq * p_hit));

            log_to_hist(k, mics[k], hist_resolution, travel_dist_at_mic,
                        scratch.energy, start, hists, chunk_buf);
          }
        }
      }

      travel_dist += hit_distance;
      scratch.transmitted *= wall.get_energy_reflection();

      if (wall.does_scatter) {
        scat_ray_impl(scratch.transmitted, wall, start, hit_point, travel_dist,
                      mics, params, hists, chunk_buf, scratch);
      }

      if (travel_dist > distance_thres ||
          scratch.transmitted.maxCoeff() < e_thres) {
        break;
      }

      specular_counter += 1;

      if (wall.does_scatter &&
          (wall.average_scatter >= 1.0f ||
           std::uniform_real_distribution<float>(0.0f, 1.0f)(rng_engine) <
               wall.average_scatter)) {
        // Stochastic (Russian-roulette) scattering: diffuse share for the next
        // segment was already delivered by scat_ray_impl (diffuse rain), so
        // zero out specular_part to avoid double-counting on receiver hits.
        dir = -wall.sample_lambertian_reflection(rng_engine);
        scratch.specular_part.setZero();
      } else {
        dir = wall.normal_reflect(dir);
        if (!wall.does_scatter) {
          scratch.specular_part.setOnes();
        } else if (wall.average_scatter < 1.0f) {
          // Importance weight (1 - s_band) / (1 - average_scatter) so the
          // expected sphere-detection weight on the next segment is (1 - s_band).
          scratch.specular_part =
              (1.f - wall.scatter) / (1.f - wall.average_scatter);
        } else {
          scratch.specular_part.setZero();
        }
      }

      start = hit_point;
    }
  }

  template <typename TraceRayFn>
  RTResult run_parallel_rays(const std::vector<MicSpec3D> &mics, size_t n_rays,
                             const RTParams &params, size_t num_threads,
                             std::uint64_t seed, TraceRayFn &&trace_ray) const {
    if (!std::isfinite(params.sound_speed) || params.sound_speed <= 0.f) {
      throw std::invalid_argument(
          "RTParams.sound_speed must be finite and positive.");
    }
    if (!std::isfinite(params.hist_bin_size) || params.hist_bin_size <= 0.f) {
      throw std::invalid_argument(
          "RTParams.hist_bin_size must be finite and positive.");
    }
    if (!std::isfinite(params.time_thres) || params.time_thres <= 0.f) {
      throw std::invalid_argument(
          "RTParams.time_thres must be finite and positive.");
    }
    if (!std::isfinite(params.receiver_radius) ||
        params.receiver_radius <= 0.f) {
      throw std::invalid_argument(
          "RTParams.receiver_radius must be finite and positive.");
    }
    if (!std::isfinite(params.energy_thres) || params.energy_thres < 0.f) {
      throw std::invalid_argument(
          "RTParams.energy_thres must be finite and >= 0.");
    }
    const double n_bins_f =
        static_cast<double>(params.time_thres) /
            static_cast<double>(params.hist_bin_size) +
        1.0;
    if (!std::isfinite(n_bins_f) ||
        n_bins_f > static_cast<double>(std::numeric_limits<int>::max() / 2)) {
      throw std::invalid_argument(
          "RTParams time_thres / hist_bin_size exceeds supported histogram "
          "size.");
    }
    const size_t n_mics = mics.size();
    const int init_cols_omni = static_cast<int>(n_bins_f);
    const int init_cols_dir = std::min(init_cols_omni, 128);

    auto make_hists = [&]() {
      MicHistograms hists;
      hists.reserve(n_mics);
      for (size_t m = 0; m < n_mics; ++m) {
        const int n_dirs = mics[m].n_dirs;
        const int cols = (n_dirs == 1) ? init_cols_omni : init_cols_dir;
        hists.emplace_back(static_cast<int>(n_bands_), n_dirs, cols);
      }
      return hists;
    };

    // Output container helper: trims marginal histograms to last nonzero bin.
    auto pack_result = [&](const MicHistograms &final_hists) {
      RTResult res;
      res.band_histograms.reserve(n_mics);
      res.dir_histograms.reserve(n_mics);
      for (size_t m = 0; m < n_mics; ++m) {
        const auto &mh = final_hists[m];
        const Eigen::Index n_bins = mh.max_nonzero_bin + 1;
        if (n_bins <= 0) {
          res.band_histograms.push_back(
              Eigen::ArrayXXf::Zero(static_cast<Eigen::Index>(n_bands_), 0));
          res.dir_histograms.push_back(
              Eigen::ArrayXXf::Zero(static_cast<Eigen::Index>(mh.n_dirs), 0));
        } else {
          res.band_histograms.push_back(mh.band_hist.leftCols(n_bins));
          if (mh.n_dirs == 1) {
            res.dir_histograms.push_back(
                mh.band_hist.leftCols(n_bins).colwise().sum());
          } else {
            res.dir_histograms.push_back(mh.dir_hist.leftCols(n_bins));
          }
        }
      }
      return res;
    };

    MicHistograms hists = make_hists();
    if (n_rays == 0 || n_mics == 0) {
      return pack_result(hists);
    }

    detail::run_parallel_ray_chunks(
        n_rays, num_threads, seed, n_bands_,
        [&](size_t r, std::mt19937_64 &chunk_rng,
            detail::ChunkHitBuffer *chunk_buf, detail::RayScratch &scratch) {
          trace_ray(r, chunk_rng, hists, chunk_buf, scratch);
        },
        [&](std::uint32_t mic, std::uint32_t dir, size_t col, const float *val,
            Eigen::Index nb) {
          hists[mic].log_hit(static_cast<int>(dir),
                             static_cast<Eigen::Index>(col), val, nb);
        });

    return pack_result(hists);
  }
};

#endif  // __SCENE_GEOMETRY_HPP__
