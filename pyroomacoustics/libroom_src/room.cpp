/*
 * Implementation of the Room class
 * Copyright (C) 2019  Robin Scheibler, Cyril Cadoux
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

#include "room.hpp"
#include "constants.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

void MeshBVH::build_from_walls(const std::vector<Wall<3>> &walls) {
  built = false;

  Eigen::Index max_faces = 0;
  for (const auto &wall : walls) {
    const Eigen::Index n = wall.corners.cols();
    if (n >= 3) max_faces += n - 2;
  }
  if (max_faces == 0) {
    face_to_wall.resize(0);
    return;
  }

  std::vector<tinybvh::bvhvec4> triangles;
  triangles.reserve(static_cast<size_t>(max_faces) * 3);
  face_to_wall.resize(max_faces);

  Eigen::Index f_offset = 0;
  std::vector<Eigen::Vector3i> wall_tris;

  auto push_corner = [&](const Wall<3> &wall, int idx) {
    const auto c = wall.corners.col(idx);
    triangles.push_back(tinybvh::bvhvec4(c[0], c[1], c[2], 0.f));
  };

  for (size_t w = 0; w < walls.size(); ++w) {
    const auto &wall = walls[w];
    const Eigen::Index n = wall.corners.cols();
    if (n < 3) continue;

    const int wall_idx = static_cast<int>(w);
    if (n == 3) {
      push_corner(wall, 0);
      push_corner(wall, 1);
      push_corner(wall, 2);
      face_to_wall(f_offset++) = wall_idx;
    } else {
      triangulate_polygon_2d(wall.flat_corners, wall_tris);
      for (const auto &tri : wall_tris) {
        push_corner(wall, tri[0]);
        push_corner(wall, tri[1]);
        push_corner(wall, tri[2]);
        face_to_wall(f_offset++) = wall_idx;
      }
    }
  }

  if (f_offset == 0) {
    face_to_wall.resize(0);
    return;
  }
  if (f_offset < max_faces) {
    face_to_wall.conservativeResize(f_offset);
  }

  bvh.settings.discardIntermediates = true;
  bvh.Build(triangles.data(), static_cast<uint32_t>(f_offset));
  built = true;
}

size_t number_image_sources_2(size_t max_order) {
  /*
  ¦* The number of image sources for a given maximum order in 2D
  ¦*/
  return 1 + 2 * max_order * (max_order + 1);
}

size_t number_image_sources_3(size_t max_order) {
  /*
  ¦* The number of image sources for a given maximum order in 3D
  ¦*/
  size_t max_order_sq = max_order * max_order;
  return 1 + 2 * max_order * (2 * max_order_sq + 3 * max_order + 4) / 3;
}

template <size_t D>
Room<D>::Room(const std::vector<Wall<D>> &_walls,
              const std::vector<int> &_obstructing_walls,
              const std::vector<Microphone<D>> &_microphones,
              float _sound_speed,
              // parameters for the image source model
              int _ism_order,
              // parameters for the ray tracing
              float _energy_thres, float _time_thres, float _mic_radius,
              float _mic_hist_res, bool _is_hybrid_sim)
    : walls(_walls),
      obstructing_walls(_obstructing_walls),
      microphones(_microphones),
      sound_speed(_sound_speed),
      ism_order(_ism_order),
      energy_thres(_energy_thres),
      time_thres(_time_thres),
      mic_radius(_mic_radius),
      mic_radius_sq(_mic_radius * _mic_radius),
      mic_hist_res(_mic_hist_res),
      is_hybrid_sim(_is_hybrid_sim),
      is_shoebox(false) {
  if constexpr (D == 3) {
    mesh_bvh.build_from_walls(walls);
  }
  init();
}

template <size_t D>
Room<D>::Room(const Vectorf<D> &_room_size,
              const Eigen::Array<float, Eigen::Dynamic, 2 * D> &_absorption,
              const Eigen::Array<float, Eigen::Dynamic, 2 * D> &_scattering,
              const std::vector<Microphone<D>> &_microphones,
              float _sound_speed,
              // parameters for the image source model
              int _ism_order,
              // parameters for the ray tracing
              float _energy_thres, float _time_thres, float _mic_radius,
              float _mic_hist_res, bool _is_hybrid_sim)
    : microphones(_microphones),
      sound_speed(_sound_speed),
      ism_order(_ism_order),
      energy_thres(_energy_thres),
      time_thres(_time_thres),
      mic_radius(_mic_radius),
      mic_radius_sq(_mic_radius * _mic_radius),
      mic_hist_res(_mic_hist_res),
      is_hybrid_sim(_is_hybrid_sim),
      is_shoebox(true),
      shoebox_size(_room_size),
      shoebox_absorption(_absorption),
      shoebox_scattering(_scattering) {
  if (shoebox_absorption.rows() != _scattering.rows()) {
    throw std::runtime_error(
        "Error: The same number of absorption and scattering coefficients are "
        "required");
  }

  make_shoebox_walls(shoebox_size, _absorption, _scattering);
  init();
}

template <>
void Room<2>::make_shoebox_walls(
    const Vectorf<2> &rs,  // room_size
    const Eigen::Array<float, Eigen::Dynamic, 4> &abs,
    const Eigen::Array<float, Eigen::Dynamic, 4> &scat) {
  Eigen::Matrix<float, 2, Eigen::Dynamic> corners;
  corners.resize(2, 2);

  corners << 0.f, rs[0], 0.f, 0.f;
  walls.push_back(Wall<2>(corners, abs.col(2), scat.col(2), "south"));

  corners << rs[0], rs[0], 0.f, rs[1];
  walls.push_back(Wall<2>(corners, abs.col(1), scat.col(1), "east"));

  corners << rs[0], 0.f, rs[1], rs[1];
  walls.push_back(Wall<2>(corners, abs.col(3), scat.col(3), "north"));

  corners << 0.f, 0.f, rs[1], 0.f;
  walls.push_back(Wall<2>(corners, abs.col(0), scat.col(0), "west"));
}

template <>
void Room<3>::make_shoebox_walls(
    const Vectorf<3> &rs,  // room_size
    const Eigen::Array<float, Eigen::Dynamic, 6> &abs,
    const Eigen::Array<float, Eigen::Dynamic, 6> &scat) {
  Eigen::Matrix<float, 3, Eigen::Dynamic> corners;
  corners.resize(3, 4);

  corners << 0.f, 0.f, 0.f, 0.f, rs[1], 0.f, 0.f, rs[1], 0.f, 0.f, rs[2], rs[2];
  walls.push_back(Wall<3>(corners, abs.col(0), scat.col(0), "west"));

  corners << rs[0], rs[0], rs[0], rs[0], 0.f, rs[1], rs[1], 0.f, 0.f, 0.f,
      rs[2], rs[2];
  walls.push_back(Wall<3>(corners, abs.col(1), scat.col(1), "east"));

  corners << 0.f, rs[0], rs[0], 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, rs[2], rs[2];
  walls.push_back(Wall<3>(corners, abs.col(2), scat.col(2), "south"));

  corners << rs[0], 0.f, 0.f, rs[0], rs[1], rs[1], rs[1], rs[1], 0.f, 0.f,
      rs[2], rs[2];
  walls.push_back(Wall<3>(corners, abs.col(3), scat.col(3), "north"));

  corners << rs[0], 0.f, 0.f, rs[0], 0.f, 0.f, rs[1], rs[1], 0.f, 0.f, 0.f, 0.f;
  walls.push_back(Wall<3>(corners, abs.col(4), scat.col(4), "floor"));

  corners << rs[0], rs[0], 0.f, 0.f, 0.f, rs[1], rs[1], 0.f, rs[2], rs[2],
      rs[2], rs[2];
  walls.push_back(Wall<3>(corners, abs.col(5), scat.col(5), "ceiling"));
}

template <size_t D>
void Room<D>::init() {
  /*
   * Constructor for non-shoebox rooms
   */
  if (walls.size() > D) {
    n_bands = walls[0].get_n_bands();
    for (auto &wall : walls)
      if (n_bands != wall.get_n_bands()) {
        throw std::runtime_error(
            "Error: All walls should have the same number of frequency bands");
      }
  } else {
    if (D == 2)
      throw std::runtime_error("Error: The minimum number of walls is 3");
    else if (D == 3)
      throw std::runtime_error("Error: The minimum number of walls is 4");
    else
      throw std::runtime_error(
          "Rooms of dimension other than 2 and 3 not supported");
  }

  // Useful for ray tracing
  max_dist = get_max_distance();
}

template <size_t D>
int Room<D>::image_source_model(const Vectorf<D> &source_location) {
  /*
   * This is the top-level method to run the image source model
   */

  // make sure the list is empty
  while (visible_sources.size() > 0) visible_sources.pop();

  if (is_shoebox) {
    return image_source_shoebox(source_location);
  } else {
    // add the original (real) source
    ImageSource<D> real_source(source_location, n_bands, microphones.size());

    // Run the image source model algorithm
    image_sources_dfs(real_source, ism_order);

    // fill the sources array in room and return
    return fill_sources();
  }
}

template <size_t D>
int Room<D>::fill_sources() {
  int n_sources = visible_sources.size();

  // Create linear arrays to store the image sources
  if (n_sources > 0) {
    // resize all the arrays
    sources.resize(D, n_sources);
    orders.resize(n_sources);
    gen_walls.resize(n_sources);
    attenuations.resize(n_bands, n_sources);
    visible_mics.resize(microphones.size(), n_sources);
    source_directions.resize(D, microphones.size() * n_sources);

    for (int i = n_sources - 1; i >= 0; i--) {
      ImageSource<D> &top = visible_sources.top();  // sample top of stack

      // fill the arrays
      sources.col(i) = top.loc;
      gen_walls.coeffRef(i) = top.gen_wall;
      orders.coeffRef(i) = top.order;
      attenuations.col(i) = top.attenuation;
      visible_mics.col(i) = top.visible_mics;

      int m = 0;
      for (auto mic = microphones.begin(); mic != microphones.end(); ++mic, ++m)
        source_directions.col(i * microphones.size() + m) =
            top.source_direction[m];

      visible_sources.pop();  // unstack
    }
  }

  return n_sources;
}

template <size_t D>
void Room<D>::image_sources_dfs(ImageSource<D> &is, int max_order) {
  /*
   * This function runs a depth first search (DFS) on the tree of image sources
   */

  ImageSource<D> new_is(n_bands, microphones.size());

  // Check the visibility of the source from the different microphones
  bool any_visible = false;
  int m = 0;
  for (auto mic = microphones.begin(); mic != microphones.end(); ++mic, ++m) {
    // is_visible_dfs checks that the source is visible from the microphone
    // and also captures the direction vector from the image source towards
    // the microphone
    bool is_visible =
        is_visible_dfs(mic->get_loc(), is, is.source_direction[m]);
    is.visible_mics.coeffRef(m) = is_visible;
    any_visible |= is_visible;
  }

  if (any_visible)
    visible_sources.push(is);  // this should push a copy onto the stack

  // If we reached maximal depth, stop
  if (max_order == 0) return;

  // Then, check all the reflections across the walls
  for (size_t wi = 0; wi < walls.size(); wi++) {
    int dir = walls[wi].reflect(is.loc, new_is.loc);  // the reflected location

    // We only check valid reflections (normals should point outward from the
    // room
    if (dir <= 0) continue;

    // The reflection is valid, fill in the image source attributes
    new_is.attenuation = is.attenuation * walls[wi].get_transmission();
    if (walls[wi].scatter.maxCoeff() > 0.f && is_hybrid_sim) {
      new_is.attenuation *= (1 - walls[wi].scatter).sqrt();
    }
    new_is.order = is.order + 1;
    new_is.gen_wall = wi;
    new_is.parent = &is;

    // Run the DFS recursion (on the last element in the array, the one we just
    // added)
    image_sources_dfs(new_is, max_order - 1);
  }
}

template <size_t D>
bool Room<D>::is_visible_dfs(const Vectorf<D> &p, ImageSource<D> &is,
                             Vectorf<D> &source_direction) {
  /*
     Returns true if the given sound source (with image source id) is visible
     from point p.

     room - the structure that contains all the sources and stuff
     p (np.array size 2 or 3) coordinates of the point where we check visibility
     imageId (int) id of the image within the SoundSource object

     Returns
     False (0) : not visible
     True (1) :  visible
     */

  if (is.parent != NULL) {
    Vectorf<D> intersection;

    // get generating wall id
    int wall_id = is.gen_wall;

    // Check if the generating wall is intersected first (O(1) rejection)
    int ret = walls[wall_id].intersection(p, is.loc, intersection);
    if (ret < 0) return false;

    // Check if an obstructing wall blocks the physical segment (p -> intersection)
    if (is_obstructed_segment(p, intersection, wall_id)) return false;

    // Check visibility of intersection point from parent source
    return is_visible_dfs(intersection, *(is.parent), source_direction);
  }

  // Original (real) source: check line of sight from p to is.loc
  if (is_obstructed_segment(p, is.loc, -1)) return false;

  // the source direction is the line between the original source and p
  // p is the intersection of the ray with the first reflection wall
  source_direction = (p - is.loc).normalized();

  // If we get here this is the original, unobstructed, source
  return true;
}

template <size_t D>
bool Room<D>::is_obstructed_segment(const Vectorf<D> &start,
                                    const Vectorf<D> &end,
                                    int ignore_wall) const {
  if (obstructing_walls.empty()) return false;

  if constexpr (D == 3) {
    if (!mesh_bvh.empty()) {
      return is_segment_obstructed_bvh(start, end);
    }
  }

  for (size_t ow = 0; ow < obstructing_walls.size(); ++ow) {
    const int wall_id = obstructing_walls[ow];
    if (wall_id == ignore_wall) continue;

    Vectorf<D> intersection;
    const int ret = walls[wall_id].intersection(start, end, intersection);
    if (ret == Wall<D>::Isect::VALID || ret == Wall<D>::Isect::BNDRY) {
      return true;
    }
  }

  return false;
}

template <size_t D>
int Room<D>::image_source_shoebox(const Vectorf<D> &source) {
  if (ism_order < 0) return 0;

  const size_t n_image_sources =
      (D == 2) ? number_image_sources_2(static_cast<size_t>(ism_order))
               : number_image_sources_3(static_cast<size_t>(ism_order));
  if (n_image_sources == 0) return 0;

  // Precompute powers of the wall transmission coefficients:
  // power k is needed up to ceil(ism_order / 2) for each wall.
  const int max_wall_pwr = (ism_order + 1) / 2;
  std::vector<Eigen::ArrayXXf> transmission_pwr(
      static_cast<size_t>(max_wall_pwr + 1), Eigen::ArrayXXf(n_bands, 2 * D));

  transmission_pwr[0].setOnes();
  if (max_wall_pwr > 0) {
    transmission_pwr[1] = (1.f - shoebox_absorption).sqrt();
    if (shoebox_scattering.maxCoeff() > 0.f && is_hybrid_sim) {
      transmission_pwr[1] *= (1.f - shoebox_scattering).sqrt();
    }
  }
  for (int i = 2; i <= max_wall_pwr; ++i) {
    transmission_pwr[i] = transmission_pwr[i - 1] * transmission_pwr[1];
  }

  // Precompute separable 1D per-axis position, reflection parity sign, and
  // attenuation tables for p in [-ism_order, ism_order].
  const int table_len = 2 * ism_order + 1;
  std::array<std::vector<float>, D> axis_pos;
  std::array<std::vector<float>, D> axis_sign;
  std::array<Eigen::ArrayXXf, D> axis_att;

  for (size_t d = 0; d < D; ++d) {
    axis_pos[d].resize(table_len);
    axis_sign[d].resize(table_len);
    axis_att[d].resize(n_bands, table_len);
    const float L = shoebox_size.coeff(d);
    const float s = source.coeff(d);
    for (int p = -ism_order; p <= ism_order; ++p) {
      const int ti = p + ism_order;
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
      axis_att[d].col(ti) =
          transmission_pwr[p1].col(2 * d) * transmission_pwr[p2].col(2 * d + 1);
    }
  }

  // Resize output matrices directly (no intermediate ImageSource heap objects).
  const size_t n_mics = microphones.size();
  sources.resize(D, n_image_sources);
  orders.resize(n_image_sources);
  orders_xyz.resize(D, n_image_sources);
  gen_walls.setConstant(n_image_sources, -1);
  attenuations.resize(n_bands, n_image_sources);
  visible_mics.setOnes(n_mics, n_image_sources);
  source_directions.resize(D, n_mics * n_image_sources);

  // Cache contiguous microphone coordinates for fast inner-loop access.
  std::vector<float> mic_x(n_mics), mic_y(n_mics), mic_z(n_mics, 0.f);
  for (size_t m = 0; m < n_mics; ++m) {
    const Vectorf<D> &loc = microphones[m].get_loc();
    mic_x[m] = loc.coeff(0);
    mic_y[m] = loc.coeff(1);
    if constexpr (D == 3) mic_z[m] = loc.coeff(2);
  }
  std::vector<float> dy_mic(n_mics), dz_mic(n_mics, 0.f), dyz_sq(n_mics);

  Eigen::ArrayXf att_yz(n_bands);
  float *src_ptr = sources.data();
  int *ord_ptr = orders.data();
  int *oxyz_ptr = orders_xyz.data();
  float *att_ptr = attenuations.data();
  float *dir_ptr = source_directions.data();

  size_t idx = 0;
  const int z_max = (D == 2) ? 0 : ism_order;

  // Walk all points of the discrete L1 ball of radius ism_order.
  for (int pz = -z_max; pz <= z_max; ++pz) {
    const int abs_z = std::abs(pz);
    const int iz = pz + ism_order;
    float loc_z = 0.f;
    if constexpr (D == 3) {
      loc_z = axis_pos[2][iz];
      const float sign_z = axis_sign[2][iz];
      for (size_t m = 0; m < n_mics; ++m) {
        dz_mic[m] = sign_z * (loc_z - mic_z[m]);
      }
    }

    const int y_max = ism_order - abs_z;
    for (int py = -y_max; py <= y_max; ++py) {
      const int abs_y = std::abs(py);
      const int iy = py + ism_order;
      const float loc_y = axis_pos[1][iy];
      const float sign_y = axis_sign[1][iy];
      const int ord_yz = abs_z + abs_y;

      if constexpr (D == 3) {
        att_yz = axis_att[1].col(iy) * axis_att[2].col(iz);
        for (size_t m = 0; m < n_mics; ++m) {
          const float dy = sign_y * (loc_y - mic_y[m]);
          dy_mic[m] = dy;
          dyz_sq[m] = dy * dy + dz_mic[m] * dz_mic[m];
        }
      } else {
        att_yz = axis_att[1].col(iy);
        for (size_t m = 0; m < n_mics; ++m) {
          const float dy = sign_y * (loc_y - mic_y[m]);
          dy_mic[m] = dy;
          dyz_sq[m] = dy * dy;
        }
      }

      const int x_max = y_max - abs_y;
      for (int px = -x_max; px <= x_max; ++px) {
        const int ix = px + ism_order;
        const float loc_x = axis_pos[0][ix];
        const float sign_x = axis_sign[0][ix];

        float *s_col = src_ptr + idx * D;
        int *o_col = oxyz_ptr + idx * D;
        s_col[0] = loc_x;
        s_col[1] = loc_y;
        o_col[0] = px;
        o_col[1] = py;
        if constexpr (D == 3) {
          s_col[2] = loc_z;
          o_col[2] = pz;
        }
        ord_ptr[idx] = ord_yz + std::abs(px);

        // Attenuation: att_yz * axis_att[0].col(ix)
        const float *ax_col = axis_att[0].data() + ix * n_bands;
        const float *ayz_ptr = att_yz.data();
        float *a_dst = att_ptr + idx * n_bands;
        for (size_t b = 0; b < n_bands; ++b) {
          a_dst[b] = ayz_ptr[b] * ax_col[b];
        }

        // Source directions for all microphones
        float *d_base = dir_ptr + (idx * n_mics) * D;
        for (size_t m = 0; m < n_mics; ++m) {
          const float dx = sign_x * (loc_x - mic_x[m]);
          const float n2 = dx * dx + dyz_sq[m];
          const float inv_n = (n2 > 0.f) ? (1.f / std::sqrt(n2)) : 0.f;
          float *d_col = d_base + m * D;
          d_col[0] = dx * inv_n;
          d_col[1] = dy_mic[m] * inv_n;
          if constexpr (D == 3) {
            d_col[2] = dz_mic[m] * inv_n;
          }
        }

        ++idx;
      }
    }
  }

  return static_cast<int>(n_image_sources);
}

template <size_t D>
float Room<D>::get_max_distance() {
  /* This function outputs a value L that is strictly larger than any distance
   that a ray can travel in straight line in the room without hitting anything.
   In other words, this function outputs the diagonal of the bounding box
   of this room.

   As we are sure that a ray reflecting from a hit_point H will hit
   another wall in less than L meters, we can use Wall::intersection()
   with the segment starting at H and of length L
  */

  if constexpr (D == 3) {
    if (!mesh_bvh.empty()) {
      const tinybvh::bvhvec3 bmin = mesh_bvh.bvh.aabbMin;
      const tinybvh::bvhvec3 bmax = mesh_bvh.bvh.aabbMax;
      const Eigen::Vector3f diag(bmax.x - bmin.x, bmax.y - bmin.y,
                                 bmax.z - bmin.z);
      return diag.norm() + 1.f;
    }
  }

  float maxX(0), maxY(0), maxZ(0);
  float minX(0), minY(0), minZ(0);
  size_t n_walls = walls.size();

  // The first step is to go over the corners of all the walls to extract
  // the min x, y and z and the max x,y and z.

  for (size_t i(0); i < n_walls; ++i) {
    const Wall<D> &wi = walls[i];

    Eigen::Vector3f max_coord(0, 0, 0);
    Eigen::Vector3f min_coord(0, 0, 0);

    if (D == 2) {
      max_coord.head(2) = wi.corners.topRows(D).rowwise().maxCoeff();
      min_coord.head(2) = wi.corners.topRows(D).rowwise().minCoeff();
    } else {
      max_coord = wi.corners.topRows(D).rowwise().maxCoeff();
      min_coord = wi.corners.topRows(D).rowwise().minCoeff();
    }

    // For the first wall, we have nothing to compare to
    if (i == 0) {
      maxX = max_coord[0];
      minX = min_coord[0];
      maxY = max_coord[1];
      minY = min_coord[1];
      maxZ = max_coord[2];
      minZ = min_coord[2];

    }
    // For the next walls, we compare to the stored min and max x,y and z
    else {
      // Update max point
      if (max_coord[0] > maxX) maxX = max_coord[0];
      if (max_coord[1] > maxY) maxY = max_coord[1];
      if (max_coord[2] > maxZ) maxZ = max_coord[2];

      // Update min point
      if (min_coord[0] < minX) minX = min_coord[0];
      if (min_coord[1] < minY) minY = min_coord[1];
      if (min_coord[2] < minZ) minZ = min_coord[2];
    }
  }

  // If we are in 2D, maxZ = minZ = 0
  // so there won't be any difference
  Eigen::Vector3f max_point(maxX, maxY, maxZ);
  Eigen::Vector3f min_point(minX, minY, minZ);

  // Return the length of the diagonal of the bounding box,  + 1
  return (min_point - max_point).norm() + 1;
}

template <size_t D>
std::tuple<Vectorf<3>, int, float> Room<D>::intersect_ray_bvh(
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

  if constexpr (D == 3) {
    mesh_bvh.bvh.Intersect(ray);
    if (ray.hit.t < t_span) {
      const int wall_idx = mesh_bvh.face_to_wall(ray.hit.prim);
      float actual_t = ray.hit.t + eps;
      // Refine distance against the wall plane to avoid eps-offset rounding drift.
      const Wall<3> &w = walls[wall_idx];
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
  }

  return std::make_tuple(hit_pos, -1, max_t);
}

template <size_t D>
bool Room<D>::is_segment_obstructed_bvh(const Vectorf<3> &start,
                                        const Vectorf<3> &end) const {
  if (obstructing_walls.empty()) return false;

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

  if constexpr (D == 3) {
    return mesh_bvh.bvh.IsOccluded(ray);
  }
  return false;
}

/*
 * Fast analytic ray-box intersection for axis-aligned ShoeBox rooms.
 *
 * For each axis `d` with non-zero ray direction (`|unit_dir[d]| >= libroom_eps`),
 * computes the ray distance `t` to the exiting boundary plane (`0` or
 * `shoebox_size[d]`) and selects the closest positive intersection. Maps the
 * winning `(axis, direction)` pair directly to the ShoeBox wall index, snaps
 * the hit coordinate onto the plane, and rejects degenerate corner/edge hits
 * whose transverse coordinates lie outside `[0, shoebox_size[d]]`.
 *
 * Returns `(hit_pos, wall_index, hit_distance)`, or `(0, -1, max_dist)` if no
 * valid boundary wall is hit.
 */
template <size_t D>
std::tuple<Vectorf<D>, int, float> Room<D>::intersect_ray_shoebox(
    const Vectorf<D> &start, const Vectorf<D> &unit_dir) const {
  Vectorf<D> hit_pos = Vectorf<D>::Zero();
  float best_t = std::numeric_limits<float>::infinity();
  int best_wall = -1;
  size_t best_axis = 0;
  bool best_pos = false;

  for (size_t d = 0; d < D; ++d) {
    const float dir_d = unit_dir[d];
    const float abs_dir_d = std::abs(dir_d);
    if (abs_dir_d < libroom_eps) continue;

    const bool pos = dir_d > 0.f;
    const float dist_plane = pos ? (shoebox_size[d] - start[d]) : start[d];
    if (dist_plane < libroom_eps) continue;

    const float t = dist_plane / abs_dir_d;
    if (t < best_t) {
      best_t = t;
      best_axis = d;
      best_pos = pos;
      if constexpr (D == 2) {
        // Room<2>::make_shoebox_walls: 0=south(y=0), 1=east(x=Lx), 2=north(y=Ly), 3=west(x=0)
        constexpr int kWallMap2D[2][2] = {{3, 1}, {0, 2}};
        best_wall = kWallMap2D[d][pos ? 1 : 0];
      } else {
        // Room<3>::make_shoebox_walls: 0=west, 1=east, 2=south, 3=north, 4=floor, 5=ceiling
        best_wall = 2 * static_cast<int>(d) + (pos ? 1 : 0);
      }
    }
  }

  if (best_wall >= 0) {
    hit_pos = start + best_t * unit_dir;
    hit_pos[best_axis] = best_pos ? shoebox_size[best_axis] : 0.f;
    // Reject degenerate corner/edge hits where a transverse coordinate falls
    // outside the box (matches legacy ShoeBox / general room termination).
    for (size_t d = 0; d < D; ++d) {
      if (d == best_axis) continue;
      if (hit_pos[d] < -libroom_eps ||
          hit_pos[d] > shoebox_size[d] + libroom_eps) {
        return std::make_tuple(Vectorf<D>::Zero(), -1, max_dist);
      }
    }
    return std::make_tuple(hit_pos, best_wall, best_t);
  }
  return std::make_tuple(hit_pos, -1, max_dist);
}

template <size_t D>
std::tuple<Vectorf<D>, int, float> Room<D>::next_wall_hit(
    const Vectorf<D> &start, const Vectorf<D> &end, bool scattered_ray) {
  /* This function is called in 2 different contexts :
   *
   * 1) When we trace the main ray : it computes the next next wall_hit
   * position given a segment defined by its endpoints.It also returns the
   * index of the wall that contains this next hit point.
   *
   * start: (array size 2 or 3) the start point of the segment. Except for
   * 		the very first ray where this point is the source, this point
   * 		is located on a wall.
   * end: (array size 2 or 3) the end point of the segment. Recall that
   * 		this point must be set so that a wall is intersected between
   * 		start and end (dist(start,end) = Room->max_dist).
   * scattered_ray: false
   *
   * :return: tuple <next_wall_hit_position, next_wall_index>
   *
   * ==================================================================
   *
   * 2) When we trace a scattered ray from the previous wall_hit point
   * back to the microphone : it checks if an (obstructing) wall stands
   * between that previous wall_hit position and the center of the microphone.
   * In that case, the scattered ray cannot reach the microphone.
   *
   * start: (array size 2 or 3) the last wall_hit position
   * end: (array size 2 or 3) the end point of the segment, ie the center
   * 		of the microphone in this case.
   * scattered_ray: true
   *
   * :return: tuple <potentially_obstructing_wall_hit_position,
   * potentially_obstructing_wall_index> If no wall is intersected, then
   * potentially_obstructing_wall_index will be -1
   *
   * In fact here we are only interested in the second element of the tuple.
   * */

  Vectorf<D> result = Vectorf<D>::Zero();
  int next_wall_index = -1;
  float hit_dist(max_dist);

  if (is_shoebox) {
    // There are no obstructing walls in shoebox rooms
    if (scattered_ray) return std::make_tuple(result, -1, 0.f);

    const Vectorf<D> delta = end - start;
    const float seg_len = delta.norm();
    if (seg_len <= libroom_eps) {
      return std::make_tuple(result, -1, hit_dist);
    }
    return intersect_ray_shoebox(start, delta / seg_len);
  } else {
    if constexpr (D == 3) {
      if (!mesh_bvh.empty()) {
        if (scattered_ray && obstructing_walls.empty()) {
          return std::make_tuple(result, -1, 0.f);
        }

        const Vectorf<3> delta = end - start;
        const float seg_len = delta.norm();
        if (seg_len <= libroom_eps) {
          return std::make_tuple(result, -1, hit_dist);
        }

        const Vectorf<3> unit_dir = delta / seg_len;
        const float max_t = scattered_ray
                                ? std::min(hit_dist, seg_len - libroom_eps)
                                : std::min(hit_dist, seg_len + libroom_eps);
        return intersect_ray_bvh(start, unit_dir, max_t);
      }
    }

    // For case 1) in non-convex rooms, the segment might intersect several
    // walls. In this case, we are only interested on the closest wall to
    // 'start'. That's why we need a min_dist variable
    // Upperbound on the min distance that we could find

    // For a scattered ray, we only check the obstructing walls
    size_t n_walls = scattered_ray ? obstructing_walls.size() : walls.size();

    for (size_t i(0); i < n_walls; ++i) {
      Wall<D> &w = scattered_ray ? walls[obstructing_walls[i]] : walls[i];

      // To store the result of this iteration
      Vectorf<D> temp_hit = Vectorf<D>::Zero();

      // As a side effect, temp_hit gets a value (VectorXf) here
      int ret = w.intersection(start, end, temp_hit);

      if (ret > -1) {
        float temp_dist = (temp_hit - start).norm();

        // Compare to min dist to see if this wall is the closest to 'start'
        // Compare to libroom_eps to be sure that this wall w is not the wall
        //   where 'start' is located ('intersects' could be true because of
        //   rounding errors)
        if (temp_dist > libroom_eps && temp_dist < hit_dist) {
          hit_dist = temp_dist;
          result = temp_hit;
          next_wall_index = scattered_ray ? obstructing_walls[i] : i;
        }
      }
    }
  }

  return std::make_tuple(result, next_wall_index, hit_dist);
}

template <size_t D>
bool Room<D>::scat_ray(const Eigen::ArrayXf &transmitted, const Wall<D> &wall,
                       const Vectorf<D> &prev_last_hit,
                       const Vectorf<D> &hit_point, float travel_dist) {
  RayScratch scratch(n_bands);
  return scat_ray_impl(transmitted, wall, prev_last_hit, hit_point, travel_dist,
                       nullptr, scratch);
}

template <size_t D>
bool Room<D>::scat_ray_impl(const Eigen::ArrayXf &transmitted,
                            const Wall<D> &wall,
                            const Vectorf<D> &prev_last_hit,
                            const Vectorf<D> &hit_point, float travel_dist,
                            MicHistograms *local_hists, RayScratch &scratch) {
  /*
    Traces a one-hop scattered ray from the last wall hit to each microphone.
    In case the scattering ray can indeed reach the microphone (no wall in
    between), we log the hit in a histogram
  */

  const float distance_thres = time_thres * sound_speed;
  const int prev_side = is_shoebox ? 0 : wall.side(prev_last_hit);

  bool ret = true;
  for (size_t k(0); k < microphones.size(); ++k) {
    const Vectorf<D> &mic_pos = microphones[k].get_loc();

    // Check distance threshold early before side / BVH obstruction / energy math.
    const Vectorf<D> hit_point_to_mic = mic_pos - hit_point;
    const double h_sq = static_cast<double>(hit_point_to_mic.squaredNorm());
    const float hop_dist = static_cast<float>(std::sqrt(h_sq));
    const float travel_dist_at_mic = travel_dist + hop_dist;
    if (travel_dist_at_mic >= distance_thres) {
      ret = false;
      continue;
    }

    /*
     * For general rooms, check that both the microphone and the previous hit
     * point are on the same side of the wall. Shoebox rooms are strictly convex
     * so interior points always lie on the same side of every wall.
     */
    if (!is_shoebox && wall.side(mic_pos) != prev_side) {
      ret = false;
      continue;
    }

    bool obstructed = false;
    if (!is_shoebox) {
      if constexpr (D == 3) {
        if (!mesh_bvh.empty()) {
          obstructed = is_segment_obstructed_bvh(hit_point, mic_pos);
        } else {
          Vectorf<D> dont_care;
          int next_wall_index(-1);
          float hit_distance(0.);
          std::tie(dont_care, next_wall_index, hit_distance) =
              next_wall_hit(hit_point, mic_pos, true);
          obstructed = (next_wall_index != -1);
        }
      } else {
        Vectorf<D> dont_care;
        int next_wall_index(-1);
        float hit_distance(0.);
        std::tie(dont_care, next_wall_index, hit_distance) =
            next_wall_hit(hit_point, mic_pos, true);
        obstructed = (next_wall_index != -1);
      }
    }

    if (obstructed) {
      ret = false;
      continue;
    }

    // Compute the scattered energy reaching the microphone (reusing scratch buffers).
    // Rationalize 1 - sqrt(1 - u) = u / (1 + sqrt(1 - u)) to avoid catastrophic
    // cancellation and underflow to 0 at large distance / small receiver_radius.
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
      // The (r_sq * p_hit) normalization factor is necessary to equalize the energy
      // of the IR computed with ray tracing to that of the image source method.
      // Ref: D. Schroeder, "Physically based real-time auralization of interactive virtual environments",
      // section 5.4, eq. 5.54.
      const double r_sq =
          static_cast<double>(travel_dist_at_mic) * travel_dist_at_mic;
      const double u_hit = mic_radius_sq / std::max(mic_radius_sq, r_sq);
      const double p_hit = u_hit / (1.0 + std::sqrt(1.0 - u_hit));
      const float inv_norm = static_cast<float>(1.0 / (r_sq * p_hit));
      scratch.energy = scratch.scat_trans * inv_norm;
      if (local_hists != nullptr) {
        microphones[k].log_histogram_to(travel_dist_at_mic, scratch.energy,
                                        hit_point, (*local_hists)[k]);
      } else {
        microphones[k].log_histogram(travel_dist_at_mic, scratch.energy,
                                     hit_point);
      }
    } else {
      ret = false;
    }
  }

  return ret;
}

template <size_t D>
void Room<D>::simul_ray(float phi, float theta, const Vectorf<D> &source_pos,
                        const Eigen::ArrayXf &energy_0) {
  RayScratch scratch(n_bands);
  simul_ray_angles_impl(phi, theta, source_pos, energy_0, rng::get_engine(),
                        nullptr, scratch);
}

template <size_t D>
void Room<D>::simul_ray_angles_impl(float phi, float theta,
                                    const Vectorf<D> &source_pos,
                                    const Eigen::ArrayXf &energy_0,
                                    std::mt19937_64 &rng_engine,
                                    MicHistograms *local_hists,
                                    RayScratch &scratch) {
  // the direction of the ray (unit vector)
  Vectorf<D> dir;
  if (D == 2)
    dir.head(2) = Eigen::Vector2f(cos(phi), sin(phi));
  else if (D == 3)
    dir.head(3) = Eigen::Vector3f(sin(theta) * cos(phi), sin(theta) * sin(phi),
                                  cos(theta));

  simul_ray_impl(dir, source_pos, energy_0, rng_engine, local_hists, scratch);
}

template <size_t D>
void Room<D>::simul_ray(const Vectorf<D> &ray_direction,
                        const Vectorf<D> &source_pos,
                        const Eigen::ArrayXf &energy_0) {
  RayScratch scratch(n_bands);
  simul_ray_impl(ray_direction, source_pos, energy_0, rng::get_engine(),
                 nullptr, scratch);
}

template <size_t D>
void Room<D>::simul_ray_impl(const Vectorf<D> &ray_direction,
                             const Vectorf<D> &source_pos,
                             const Eigen::ArrayXf &energy_0,
                             std::mt19937_64 &rng_engine,
                             MicHistograms *local_hists,
                             RayScratch &scratch) {
  /*This function simulates one ray and fills the output vectors of
   every microphone with all the entries produced by this ray
   (any specular or scattered ray reaching a microphone) */

  // ------------------ INIT --------------------
  Vectorf<D> start = source_pos;
  Vectorf<D> dir = ray_direction;
  int next_wall_index(0);

  // Reuse per-worker scratch arrays to avoid heap allocations per ray/bounce.
  scratch.transmitted = energy_0;
  scratch.specular_part.setOnes();
  float travel_dist = 0;

  // To count the number of times the ray bounces on the walls
  // For hybrid generation we add a ray to output only if specular_counter
  // is higher than the ism order.
  int specular_counter(0);

  // Convert the energy threshold to transmission threshold
  const float e_thres = energy_0.maxCoeff() * energy_thres;
  const float distance_thres = time_thres * sound_speed;
  const float mic_radius_eps = mic_radius + libroom_eps;
  const float mic_radius_eps_sq = mic_radius_eps * mic_radius_eps;

  //------------------ RAY TRACING --------------------

  Vectorf<D> hit_point;

  while (true) {
    // Find the next hit point
    float hit_distance(0);
    if (is_shoebox) {
      std::tie(hit_point, next_wall_index, hit_distance) =
          intersect_ray_shoebox(start, dir);
    } else if constexpr (D == 3) {
      if (!mesh_bvh.empty()) {
        std::tie(hit_point, next_wall_index, hit_distance) =
            intersect_ray_bvh(start, dir, max_dist);
      } else {
        std::tie(hit_point, next_wall_index, hit_distance) =
            next_wall_hit(start, start + dir * max_dist, false);
      }
    } else {
      std::tie(hit_point, next_wall_index, hit_distance) =
          next_wall_hit(start, start + dir * max_dist, false);
    }

    // If no wall is hit (rounding errors), stop the ray
    if (next_wall_index == -1) break;

    // Intersected wall
    const Wall<D> &wall = walls[next_wall_index];

    // Check if the specular ray hits any of the microphone
    // In hybrid simulations, the specular paths with up to ism_order
    // reflections are already produced by the image source model.
    if (!(is_hybrid_sim && specular_counter <= ism_order) &&
        scratch.specular_part.maxCoeff() > 0.f) {
      for (size_t k(0); k < microphones.size(); k++) {
        // Compute the distance between the line defined by (start, hit_point)
        // and the center of the microphone (mic_pos)
        const Vectorf<D> to_mic = microphones[k].get_loc() - start;
        const float impact_distance = to_mic.dot(dir);

        const bool impacts = -libroom_eps < impact_distance &&
                             impact_distance < hit_distance + libroom_eps;

        // If yes, we compute the ray's transmitted amplitude at the mic
        // and we continue the ray
        if (impacts &&
            (to_mic - dir * impact_distance).squaredNorm() < mic_radius_eps_sq) {
          const float distance = fabsf(impact_distance);
          const float travel_dist_at_mic = travel_dist + distance;
          if (travel_dist_at_mic <= libroom_eps) {
            continue;
          }

          // The (r_sq * p_hit) normalization factor is necessary to equalize the energy
          // of the IR computed with ray tracing to that of the image source method.
          // Ref: D. Schroeder, "Physically based real-time auralization of interactive virtual environments",
          // section 5.4, eq. 5.54.
          const double r_sq =
              static_cast<double>(travel_dist_at_mic) * travel_dist_at_mic;
          const double u_hit = mic_radius_sq / std::max(mic_radius_sq, r_sq);
          const double p_hit = u_hit / (1.0 + std::sqrt(1.0 - u_hit));
          scratch.energy = scratch.transmitted * scratch.specular_part *
                           static_cast<float>(1.0 / (r_sq * p_hit));

          if (local_hists != nullptr) {
            microphones[k].log_histogram_to(travel_dist_at_mic, scratch.energy,
                                            start, (*local_hists)[k]);
          } else {
            microphones[k].log_histogram(travel_dist_at_mic, scratch.energy,
                                         start);
          }
        }
      }
    }

    // Update the characteristics
    travel_dist += hit_distance;
    scratch.transmitted *= wall.get_energy_reflection();

    // Let's shoot the scattered ray induced by the rebound on the wall
    if (wall.does_scatter) {
      scat_ray_impl(scratch.transmitted, wall, start, hit_point, travel_dist,
                    local_hists, scratch);
    }

    // Check if we reach the thresholds for this ray
    if (travel_dist > distance_thres || scratch.transmitted.maxCoeff() < e_thres)
      break;

    // set up for next iteration
    specular_counter += 1;

    if (wall.does_scatter &&
        (wall.average_scatter >= 1.0f ||
         std::uniform_real_distribution<float>(0.0f, 1.0f)(rng_engine) <
             wall.average_scatter)) {
      // Stochastic (Russian-roulette) scattering: reflect diffusely with
      // probability equal to wall.average_scatter, otherwise specularly.
      // The scattered share for the next segment was already delivered by
      // scat_ray_impl (diffuse rain), so zero out specular_part to avoid
      // double-counting it on receiver sphere hits.
      // We inverse the direction because the wall normal is pointing outward.
      dir = -wall.sample_lambertian_reflection(rng_engine);
      scratch.specular_part.setZero();
    } else {
      dir = wall.normal_reflect(dir);  // conserves length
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

template <size_t D>
template <typename TraceRayFn>
void Room<D>::run_parallel_rays(size_t n_rays, size_t num_threads,
                                TraceRayFn &&trace_ray) {
  if (n_rays == 0) return;

  const size_t n_workers =
      std::max<size_t>(1, std::min(num_threads, n_rays));

  // Single-threaded fast path (avoids thread launch and histogram merge).
  if (n_workers == 1 || n_rays < 64) {
    auto &engine = rng::get_engine();
    RayScratch scratch(n_bands);
    for (size_t r = 0; r < n_rays; ++r) {
      trace_ray(r, engine, nullptr, scratch);
    }
    return;
  }

  // Draw deterministic per-worker seeds from the package-wide RNG.
  std::vector<std::uint64_t> seeds(n_workers);
  auto &global_engine = rng::get_engine();
  for (size_t t = 0; t < n_workers; ++t) {
    seeds[t] = global_engine();
  }

  // Allocate per-worker local histograms [worker][mic][dir] for lock-free logging.
  // Pre-allocate columns for omni mics (n_dirs == 1) and lazily allocate (0 cols)
  // for directional mics so large grids (e.g. SOFA) only allocate hit directions.
  const size_t n_mics = microphones.size();
  std::vector<MicHistograms> thread_hists(n_workers);
  for (size_t t = 0; t < n_workers; ++t) {
    thread_hists[t].resize(n_mics);
    for (size_t m = 0; m < n_mics; ++m) {
      const size_t n_dirs = microphones[m].histograms.size();
      const int init_cols =
          (n_dirs == 1)
              ? static_cast<int>(microphones[m].histograms[0].num_cols())
              : 0;
      thread_hists[t][m].reserve(n_dirs);
      for (size_t d = 0; d < n_dirs; ++d) {
        thread_hists[t][m].emplace_back(static_cast<int>(n_bands), init_cols);
      }
    }
  }

  std::exception_ptr first_exc = nullptr;
  std::mutex exc_mutex;

  // Interleaved (strided) ray assignment gives uniform load balance and
  // deterministic per-worker ray order.
  auto worker = [&](size_t t) {
    try {
      std::mt19937_64 local_rng(seeds[t]);
      MicHistograms *local_hists = &thread_hists[t];
      RayScratch scratch(n_bands);
      for (size_t r = t; r < n_rays; r += n_workers) {
        trace_ray(r, local_rng, local_hists, scratch);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
  };

  struct ThreadJoinGuard {
    std::vector<std::thread> &threads;
    ~ThreadJoinGuard() {
      for (auto &th : threads) {
        if (th.joinable()) th.join();
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(n_workers - 1);
  {
    ThreadJoinGuard join_guard{threads};
    for (size_t t = 1; t < n_workers; ++t) {
      threads.emplace_back(worker, t);
    }
    worker(0);
  }

  if (first_exc) std::rethrow_exception(first_exc);

  // Merge worker histograms in deterministic order.
  for (size_t t = 0; t < n_workers; ++t) {
    for (size_t m = 0; m < n_mics; ++m) {
      const size_t n_dirs = microphones[m].histograms.size();
      for (size_t d = 0; d < n_dirs; ++d) {
        microphones[m].histograms[d].merge(thread_hists[t][m][d]);
      }
    }
  }
}

template <size_t D>
void Room<D>::ray_tracing(
    const Eigen::Matrix<float, D - 1, Eigen::Dynamic> &angles,
    const Vectorf<D> &source_pos, size_t num_threads) {
  const size_t n_rays = static_cast<size_t>(angles.cols());
  if (n_rays == 0) return;

  float energy_value = constants::ENERGY_0 / n_rays;
  Eigen::ArrayXf energy_0 = Eigen::ArrayXf::Ones(n_bands) * energy_value;

  run_parallel_rays(
      n_rays, num_threads,
      [&](size_t k, std::mt19937_64 &engine, MicHistograms *local_hists,
          RayScratch &scratch) {
        float phi = angles.coeff(0, k);
        float theta = constants::HALF_PI;
        if (D == 3) theta = angles.coeff(1, k);
        simul_ray_angles_impl(phi, theta, source_pos, energy_0, engine,
                              local_hists, scratch);
      });
}

template <size_t D>
void Room<D>::ray_tracing(
    const Eigen::Matrix<float, Eigen::Dynamic, D> &unit_vectors,
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> &energies,
    const Vectorf<D> &source_pos, size_t num_threads) {
  if (unit_vectors.rows() != energies.rows()) {
    throw std::runtime_error(
        "Error: The same number of rays and energies is expected.");
  }

  const size_t n_rays = static_cast<size_t>(unit_vectors.rows());
  if (n_rays == 0) return;

  float energy_0 = constants::ENERGY_0 / n_rays;

  run_parallel_rays(
      n_rays, num_threads,
      [&](size_t r, std::mt19937_64 &engine, MicHistograms *local_hists,
          RayScratch &scratch) {
        const Vectorf<D> dir = unit_vectors.row(r);
        scratch.ray_energy = energy_0 * energies.row(r).transpose().array();
        simul_ray_impl(dir, source_pos, scratch.ray_energy, engine, local_hists,
                       scratch);
      });
}

template <size_t D>
void Room<D>::ray_tracing(size_t nb_phis, size_t nb_thetas,
                          const Vectorf<D> &source_pos, size_t num_threads) {
  if (nb_phis == 0 || nb_thetas == 0) return;

  float energy_value = constants::ENERGY_0 / (nb_phis * nb_thetas);
  Eigen::ArrayXf energy_0 = Eigen::ArrayXf::Ones(n_bands) * energy_value;
  const size_t total_rays = (D == 2) ? nb_phis : (nb_phis * nb_thetas);

  run_parallel_rays(
      total_rays, num_threads,
      [&](size_t r, std::mt19937_64 &engine, MicHistograms *local_hists,
          RayScratch &scratch) {
        size_t i = (D == 2) ? r : (r / nb_thetas);
        size_t j = (D == 2) ? 0 : (r % nb_thetas);
        float phi = constants::TWO_PI * static_cast<float>(i) / nb_phis;
        float theta =
            (D == 2) ? constants::HALF_PI
                     : std::acos(2.f * (static_cast<float>(j) / nb_thetas) -
                                 1.f);
        simul_ray_angles_impl(phi, theta, source_pos, energy_0, engine,
                              local_hists, scratch);
      });
}

template <size_t D>
void Room<D>::ray_tracing(size_t n_rays, const Vectorf<D> &source_pos,
                          size_t num_threads) {
  if (n_rays == 0) return;

  float energy_value = constants::ENERGY_0 / n_rays;
  Eigen::ArrayXf energy_0 = Eigen::ArrayXf::Ones(n_bands) * energy_value;

  if constexpr (D == 3) {
    const float offset = 2.f / n_rays;
    const float increment = constants::PI * (3.f - std::sqrt(5.f));

    run_parallel_rays(
        n_rays, num_threads,
        [&](size_t i, std::mt19937_64 &engine, MicHistograms *local_hists,
            RayScratch &scratch) {
          const float z = (i * offset - 1.f) + offset * 0.5f;
          const float rho = std::sqrt(std::max(0.f, 1.f - z * z));
          const float phi = i * increment;
          const Vectorf<3> dir(std::cos(phi) * rho, std::sin(phi) * rho, z);
          simul_ray_impl(dir, source_pos, energy_0, engine, local_hists,
                         scratch);
        });
  } else if constexpr (D == 2) {
    const float offset = constants::TWO_PI / n_rays;
    run_parallel_rays(
        n_rays, num_threads,
        [&](size_t i, std::mt19937_64 &engine, MicHistograms *local_hists,
            RayScratch &scratch) {
          simul_ray_angles_impl(i * offset, 0.f, source_pos, energy_0, engine,
                                local_hists, scratch);
        });
  }
}

template <size_t D>
bool Room<D>::contains(const Vectorf<D> point) {
  /*This methods checks if a point is contained in the room

   point: (array size 2 or 3) representing a point in the room

   :returs: true if the point is inside the room, false otherwise*/

  if constexpr (D == 3) {
    if (!mesh_bvh.empty()) {
      const float eps = libroom_eps;
      const tinybvh::bvhvec3 bmin = mesh_bvh.bvh.aabbMin;
      const tinybvh::bvhvec3 bmax = mesh_bvh.bvh.aabbMax;
      if (point[0] < bmin.x - eps || point[0] > bmax.x + eps ||
          point[1] < bmin.y - eps || point[1] > bmax.y + eps ||
          point[2] < bmin.z - eps || point[2] > bmax.z + eps) {
        return false;
      }

      // Cast random unit rays outward from point and count mesh crossings.
      constexpr int max_attempts = 64;
      constexpr float edge_tol = 1e-4f;
      for (int attempt = 0; attempt < max_attempts; ++attempt) {
        const float z = rng::uniform(-1.f, 1.f);
        const float phi = rng::uniform(0.f, constants::TWO_PI);
        const float rho = std::sqrt(std::max(0.f, 1.f - z * z));
        const Vectorf<3> dir(rho * std::cos(phi), rho * std::sin(phi), z);

        size_t n_intersections = 0;
        bool ambiguous = false;
        float t_offset = 0.f;

        while (t_offset < max_dist) {
          const float t_span = max_dist - t_offset;
          tinybvh::Ray ray(
              tinybvh::bvhvec3(point[0] + t_offset * dir[0],
                               point[1] + t_offset * dir[1],
                               point[2] + t_offset * dir[2]),
              tinybvh::bvhvec3(dir[0], dir[1], dir[2]), t_span);
          mesh_bvh.bvh.Intersect(ray);
          if (ray.hit.t >= t_span) break;

          // Retry if ray hits right at origin or grazes a triangle edge.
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
  }

  // ------- USING RAY CASTING ALGO -------
  // First we need to build a point outside the room
  // For this we take the min (x,y,z) point and subtract 1 (arbitrary) to each
  // coordinate

  size_t n_walls = walls.size();

  Eigen::Matrix<float, D, 2> min_coord;
  min_coord.setZero();

  for (size_t i(0); i < n_walls; ++i) {
    Wall<D> &wi = this->get_wall(i);

    // First iteration
    if (i == 0) {
      min_coord.col(0) = wi.corners.rowwise().minCoeff();
    } else {
      min_coord.col(1) = wi.corners.rowwise().minCoeff();
      min_coord.col(0) = min_coord.rowwise().minCoeff();
    }
  }

  Vectorf<D> outside_point = min_coord.col(0);

  // ------------------------------------------

  // Now we build a segment between 'outside_point' and 'point'
  // We must look at the number of walls that intersect this segment

  size_t n_intersections(0);
  bool ambiguous_intersection = false;

  do {
    // We restart the computation with a modified output_point as long as we
    // find an ambiguous intersection (on the edge or on the endpoint of a
    // segment) Note : ambiguous intersection means that Wall::intersects()
    // method gives a result strictly above 0

    n_intersections = 0;
    ambiguous_intersection = false;

    outside_point[0] -= rng::uniform(0.05f, 0.54f);
    outside_point[1] -= rng::uniform(0.05f, 0.8461f);

    if (D == 3)
    {
      outside_point[2] -= rng::uniform(0.05f, 0.501f);
    }

    for (size_t i(0); i < n_walls; ++i) {
      Wall<D> &w = walls[i];
      int result = w.intersects(outside_point, point);
      ambiguous_intersection = ambiguous_intersection || (result > 0);

      if (result > -1) {
        n_intersections++;
      }
    }
  } while (ambiguous_intersection);

  // If an odd number of walls have been intersected,
  // then the point is in the room  => return true
  return ((n_intersections % 2) == 1);
}
