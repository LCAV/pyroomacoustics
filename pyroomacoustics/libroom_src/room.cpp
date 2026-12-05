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
#include <cmath>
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

void MeshBVH::build_from_mesh(const MeshVertices &vertices,
                              const MeshFaces &faces,
                              const Eigen::VectorXi &face_to_wall_in,
                              size_t n_walls) {
  built = false;

  const Eigen::Index n_verts = vertices.rows();
  const Eigen::Index n_faces = faces.rows();

  if (n_faces == 0) {
    face_to_wall.resize(0);
    return;
  }
  if (face_to_wall_in.size() != n_faces) {
    throw std::invalid_argument(
        "Error: face_to_wall length must match the number of mesh faces");
  }

  std::vector<tinybvh::bvhvec4> triangles(static_cast<size_t>(n_faces) * 3);
  for (Eigen::Index f = 0; f < n_faces; ++f) {
    const int w = face_to_wall_in(f);
    if (w < 0 || static_cast<size_t>(w) >= n_walls) {
      throw std::invalid_argument(
          "Error: face_to_wall contains an out-of-range wall index");
    }
    for (int k = 0; k < 3; ++k) {
      const int v = faces(f, k);
      if (v < 0 || v >= n_verts) {
        throw std::invalid_argument(
            "Error: faces contains an out-of-range vertex index");
      }
      triangles[static_cast<size_t>(f) * 3 + k] =
          tinybvh::bvhvec4(vertices(v, 0), vertices(v, 1), vertices(v, 2), 0.f);
    }
  }

  face_to_wall = face_to_wall_in;
  bvh.settings.discardIntermediates = true;
  bvh.Build(triangles.data(), static_cast<uint32_t>(n_faces));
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

template <size_t D>
Room<D>::Room(const std::vector<Wall<D>> &_walls,
              const std::vector<int> &_obstructing_walls,
              const MeshVertices &_vertices, const MeshFaces &_faces,
              const Eigen::VectorXi &_face_to_wall,
              const std::vector<Microphone<D>> &_microphones,
              float _sound_speed, int _ism_order, float _energy_thres,
              float _time_thres, float _mic_radius, float _mic_hist_res,
              bool _is_hybrid_sim)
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
    if (_faces.rows() > 0) {
      mesh_bvh.build_from_mesh(_vertices, _faces, _face_to_wall, walls.size());
    } else {
      mesh_bvh.build_from_walls(walls);
    }
  }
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
  // precompute powers of the transmission coefficients
  std::vector<Eigen::ArrayXXf> transmission_pwr;
  for (int i(0); i <= ism_order; ++i)
    transmission_pwr.push_back(Eigen::ArrayXXf(n_bands, 2 * D));

  transmission_pwr[0].setOnes();
  if (ism_order > 0) {
    transmission_pwr[1] = (1.f - shoebox_absorption).sqrt();
    if (shoebox_scattering.maxCoeff() > 0.f && is_hybrid_sim) {
      transmission_pwr[1] *= (1 - shoebox_scattering).sqrt();
    }
  }
  for (int i = 2; i <= ism_order; ++i)
    transmission_pwr[i] = transmission_pwr[i - 1] * transmission_pwr[1];

  // make sure the list is empty
  int n_image_sources = number_image_sources_3(ism_order);
  if (D == 2) n_image_sources = number_image_sources_2(ism_order);

  std::vector<ImageSource<D>> image_sources(
      n_image_sources, ImageSource<D>(n_bands, microphones.size()));
  int img_src_index = 0;

  // L1 ball of room images
  int point[3] = {0, 0, 0};

  // Take 2D case into account
  int z_max = ism_order;
  if (D == 2) z_max = 0;

  // Walk on all the points of the discrete L! ball of radius ism_order
  for (point[2] = -z_max; point[2] <= z_max; point[2]++) {
    int y_max = ism_order - abs(point[2]);
    for (point[1] = -y_max; point[1] <= y_max; point[1]++) {
      int x_max = y_max - abs(point[1]);
      if (x_max < 0) x_max = 0;

      for (point[0] = -x_max; point[0] <= x_max; point[0]++) {
        ImageSource<D> &is = image_sources[img_src_index++];
        // is.visible_mics.resize(microphones.size());
        is.visible_mics.setOnes();  // everything is visible

        // Now compute the reflection, the order, and the multiplicative
        // constant
        for (size_t d = 0; d < D; d++) {
          // Compute the reflected source
          int abs_point = abs(point[d]);
          float step = abs_point % 2 == 1
                           ? shoebox_size.coeff(d) - source.coeff(d)
                           : source.coeff(d);

          is.loc[d] = point[d] * shoebox_size.coeff(d) + step;

          // compute the source direction
          is.order_xyz[d] = point[d];
          int m = 0;
          for (auto mic = microphones.begin(); mic != microphones.end();
               ++mic, ++m) {
            if (abs_point % 2 == 1)
              is.source_direction[m].coeffRef(d) =
                  is.loc[d] - mic->get_loc().coeff(d);
            else
              is.source_direction[m].coeffRef(d) =
                  mic->get_loc().coeff(d) - is.loc[d];
          }

          // source order is just the sum of absolute values of reflection
          // indices
          is.order += abs_point;

          // attenuation can also be computed this way
          int p1 = 0, p2 = 0;
          if (point[d] > 0) {
            p1 = point[d] / 2;
            p2 = (point[d] + 1) / 2;
          } else if (point[d] < 0) {
            p1 = abs((point[d] - 1) / 2);
            p2 = abs(point[d] / 2);
          }
          is.attenuation *=
              transmission_pwr[p1].col(2 * d);  // 'west' absorption factor
          is.attenuation *=
              transmission_pwr[p2].col(2 * d + 1);  // 'east' absorption factor
        }
      }
    }
  }

  // Create linear arrays to store the image sources
  if (n_image_sources > 0) {
    // resize all the arrays
    sources.resize(D, n_image_sources);
    orders.resize(n_image_sources);
    orders_xyz.resize(D, n_image_sources);
    gen_walls.resize(n_image_sources);
    attenuations.resize(n_bands, n_image_sources);
    visible_mics.resize(microphones.size(), n_image_sources);
    source_directions.resize(D, microphones.size() * n_image_sources);

    for (std::vector<int>::size_type idx = 0; idx < image_sources.size();
         ++idx) {
      ImageSource<D> &top = image_sources[idx];  // sample top of stack

      // fill the arrays
      sources.col(idx) = top.loc;
      gen_walls.coeffRef(idx) = top.gen_wall;
      orders.coeffRef(idx) = top.order;
      orders_xyz.col(idx) = top.order_xyz;
      attenuations.col(idx) = top.attenuation;
      visible_mics.col(idx) = top.visible_mics;

      int m = 0;
      for (auto mic = microphones.begin(); mic != microphones.end(); ++mic, ++m)
        source_directions.col(idx * microphones.size() + m) =
            top.source_direction[m].normalized();
    }
  }

  // return number images
  return n_image_sources;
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

  const static std::vector<std::vector<int>> shoebox_orders = {
      {0, 1, 2}, {1, 0, 2}, {2, 0, 1}};

  Vectorf<D> result;
  int next_wall_index = -1;
  float hit_dist(max_dist);

  if (is_shoebox) {
    // There are no obstructing walls in shoebox rooms
    if (scattered_ray) return std::make_tuple(result, -1, 0.);

    // The direction vector
    Vectorf<D> dir = end - start;

    for (size_t shoebox_orders_idx = 0 ; shoebox_orders_idx < D ; shoebox_orders_idx++)
    {
      auto d = shoebox_orders[shoebox_orders_idx];

      float abs_dir0 = std::abs(dir[d[0]]);
      if (abs_dir0 < libroom_eps) continue;

      // distance to plane
      float distance = 0.;

      // this wil tell us if the front or back plane is hit
      int ind_inc = 0;

      if (dir[d[0]] < 0) {
        result[d[0]] = 0.;
        distance = start[d[0]];
        ind_inc = 0;
      } else {
        result[d[0]] = shoebox_size[d[0]];
        distance = shoebox_size[d[0]] - start[d[0]];
        ind_inc = 1;
      }

      if (distance < libroom_eps) continue;

      float ratio = distance / abs_dir0;

      // Now compute the intersection point and verify if intersection happens
      for (size_t i = 1; i < D; ++i) {
        result[d[i]] = start[d[i]] + ratio * dir[d[i]];
        // when there is no intersection, we jump to the next plane
        if (result[d[i]] <= -libroom_eps ||
            shoebox_size[d[i]] + libroom_eps <= result[d[i]])
          goto next_plane;
      }

      // if we get here, there is intersection with this wall
      next_wall_index = 2 * d[0] + ind_inc;

      hit_dist = (result - start).norm();

      break;

    next_plane:
      (void)0;  // no op
    }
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
  return scat_ray_impl(transmitted, wall, prev_last_hit, hit_point, travel_dist,
                       nullptr);
}

template <size_t D>
bool Room<D>::scat_ray_impl(const Eigen::ArrayXf &transmitted,
                            const Wall<D> &wall,
                            const Vectorf<D> &prev_last_hit,
                            const Vectorf<D> &hit_point, float travel_dist,
                            MicHistograms *local_hists) {
  /*
    Traces a one-hop scattered ray from the last wall hit to each microphone.
    In case the scattering ray can indeed reach the microphone (no wall in
    between), we log the hit in a histogram
  */

  float distance_thres = time_thres * sound_speed;

  bool ret = true;
  for (size_t k(0); k < microphones.size(); ++k) {
    Vectorf<D> mic_pos = microphones[k].get_loc();

    /*
     * We also need to check that both the microphone and the
     * previous hit point are on the same side of the wall
     */
    if (wall.side(mic_pos) != wall.side(prev_last_hit)) {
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

    // If no wall obstructs the scattered ray
    if (!obstructed) {
      // As the ray is shot towards the microphone center,
      // the hop dist can be easily computed
      Vectorf<D> hit_point_to_mic = mic_pos - hit_point;
      float hop_dist = hit_point_to_mic.norm();
      float travel_dist_at_mic = travel_dist + hop_dist;

      // compute the scattered energy reaching the microphone
      double h_sq = hop_dist * hop_dist;
      float p_hit_equal = 1.f - sqrt(1.f - mic_radius_sq / std::max(mic_radius_sq, h_sq));
      // cosine angle should be positive, but could be negative if normal is
      // facing out of room so we take abs
      float p_lambert = 2 * std::abs(wall.cosine_angle(hit_point_to_mic));
      Eigen::ArrayXf scat_trans = wall.scatter * transmitted * p_hit_equal * p_lambert;

      // We add an entry to output and we increment the right element
      // of scat_per_slot
      if (travel_dist_at_mic < distance_thres && scat_trans.maxCoeff() > energy_thres)
      {
        // The (r_sq * p_hit) normalization factor is necessary to equalize the energy
        // of the IR computed with ray tracing to that of the image source method.
        // Ref: D. Schroeder, "Physically based real-time auralization of interactive virtual environments",
        // section 5.4, eq. 5.54.
        double r_sq = double(travel_dist_at_mic) * travel_dist_at_mic;
        auto p_hit =
            (1 - sqrt(1 - mic_radius_sq / std::max(mic_radius_sq, r_sq)));
        Eigen::ArrayXf energy = scat_trans / (r_sq * p_hit);
        if (local_hists != nullptr) {
          microphones[k].log_histogram_to(travel_dist_at_mic, energy, hit_point,
                                          (*local_hists)[k]);
        } else {
          microphones[k].log_histogram(travel_dist_at_mic, energy, hit_point);
        }
      } else
        ret = false;
    } else {
      ret = false;  // if a wall intersects the scattered ray, we return false
    }
  }

  return ret;
}

template <size_t D>
void Room<D>::simul_ray(float phi, float theta, const Vectorf<D> &source_pos,
                        const Eigen::ArrayXf &energy_0) {
  simul_ray_angles_impl(phi, theta, source_pos, energy_0, rng::get_engine(),
                        nullptr);
}

template <size_t D>
void Room<D>::simul_ray_angles_impl(float phi, float theta,
                                    const Vectorf<D> &source_pos,
                                    const Eigen::ArrayXf &energy_0,
                                    std::mt19937_64 &rng_engine,
                                    MicHistograms *local_hists) {
  // the direction of the ray (unit vector)
  Vectorf<D> dir;
  if (D == 2)
    dir.head(2) = Eigen::Vector2f(cos(phi), sin(phi));
  else if (D == 3)
    dir.head(3) = Eigen::Vector3f(sin(theta) * cos(phi), sin(theta) * sin(phi),
                                  cos(theta));

  simul_ray_impl(dir, source_pos, energy_0, rng_engine, local_hists);
}

template <size_t D>
void Room<D>::simul_ray(const Vectorf<D> &ray_direction,
                        const Vectorf<D> &source_pos,
                        const Eigen::ArrayXf &energy_0) {
  simul_ray_impl(ray_direction, source_pos, energy_0, rng::get_engine(),
                 nullptr);
}

template <size_t D>
void Room<D>::simul_ray_impl(const Vectorf<D> &ray_direction,
                             const Vectorf<D> &source_pos,
                             const Eigen::ArrayXf &energy_0,
                             std::mt19937_64 &rng_engine,
                             MicHistograms *local_hists) {
  /*This function simulates one ray and fills the output vectors of
   every microphone with all the entries produced by this ray
   (any specular or scattered ray reaching a microphone) */

  // ------------------ INIT --------------------
  Vectorf<D> start = source_pos;
  Vectorf<D> dir = ray_direction;
  int next_wall_index(0);

  // The ray's characteristics
  Eigen::ArrayXf transmitted = Eigen::ArrayXf::Ones(n_bands) * energy_0;
  Eigen::ArrayXf energy = Eigen::ArrayXf::Ones(n_bands);
  float travel_dist = 0;

  // To count the number of times the ray bounces on the walls
  // For hybrid generation we add a ray to output only if specular_counter
  // is higher than the ism order.
  int specular_counter(0);

  // Convert the energy threshold to transmission threshold
  float e_thres = energy_0.maxCoeff() * energy_thres;
  float distance_thres = time_thres * sound_speed;

  //------------------ RAY TRACING --------------------

  Vectorf<D> hit_point;

  while (true) {
    // Find the next hit point
    float hit_distance(0);
    if constexpr (D == 3) {
      if (!is_shoebox && !mesh_bvh.empty()) {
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
    if (!(is_hybrid_sim && specular_counter <= ism_order)) {
      for (size_t k(0); k < microphones.size(); k++) {
        // Compute the distance between the line defined by (start, hit_point)
        // and the center of the microphone (mic_pos)
        Vectorf<D> to_mic = microphones[k].get_loc() - start;
        float impact_distance = to_mic.dot(dir);

        bool impacts = -libroom_eps < impact_distance &&
                       impact_distance < hit_distance + libroom_eps;

        // If yes, we compute the ray's transmitted amplitude at the mic
        // and we continue the ray
        if (impacts && (to_mic - dir * impact_distance).norm() <
                           mic_radius + libroom_eps) {
          float distance = fabsf(impact_distance);
          float travel_dist_at_mic = travel_dist + distance;

          // The (r_sq * p_hit) normalization factor is necessary to equalize the energy
          // of the IR computed with ray tracing to that of the image source method.
          // Ref: D. Schroeder, "Physically based real-time auralization of interactive virtual environments",
          // section 5.4, eq. 5.54.
          double r_sq = double(travel_dist_at_mic) * travel_dist_at_mic;
          auto p_hit =
              (1 - sqrt(1 - mic_radius_sq / std::max(mic_radius_sq, r_sq)));
          energy = transmitted / (r_sq * p_hit);

          if (local_hists != nullptr) {
            microphones[k].log_histogram_to(travel_dist_at_mic, energy, start,
                                            (*local_hists)[k]);
          } else {
            microphones[k].log_histogram(travel_dist_at_mic, energy, start);
          }
        }
      }
    }

    // Update the characteristics
    travel_dist += hit_distance;
    transmitted *= wall.get_energy_reflection();

    // Let's shoot the scattered ray induced by the rebound on the wall
    if (wall.does_scatter) {
      scat_ray_impl(transmitted, wall, start, hit_point, travel_dist,
                    local_hists);
    }

    // Check if we reach the thresholds for this ray
    if (travel_dist > distance_thres || transmitted.maxCoeff() < e_thres) break;

    // set up for next iteration
    specular_counter += 1;

    dir = wall.normal_reflect(dir);  // conserves length

    if (wall.does_scatter) {
      // Compute the scattered direction.
      // We inverse the direction because the wall normal is pointing outward.
      Vectorf<D> scat_dir = -wall.sample_lambertian_reflection(rng_engine);
      dir = wall.average_scatter * scat_dir + (1.f - wall.average_scatter) * dir;
      dir = dir.normalized();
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
    for (size_t r = 0; r < n_rays; ++r) {
      trace_ray(r, engine, nullptr);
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
  const size_t n_mics = microphones.size();
  std::vector<MicHistograms> thread_hists(n_workers);
  for (size_t t = 0; t < n_workers; ++t) {
    thread_hists[t].resize(n_mics);
    for (size_t m = 0; m < n_mics; ++m) {
      const size_t n_dirs = microphones[m].histograms.size();
      const int init_cols =
          n_dirs > 0 ? static_cast<int>(microphones[m].histograms[0].num_cols())
                     : 1;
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
      for (size_t r = t; r < n_rays; r += n_workers) {
        trace_ray(r, local_rng, local_hists);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(exc_mutex);
      if (!first_exc) first_exc = std::current_exception();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(n_workers - 1);
  for (size_t t = 1; t < n_workers; ++t) {
    threads.emplace_back(worker, t);
  }
  worker(0);
  for (auto &th : threads) {
    th.join();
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
      [&](size_t k, std::mt19937_64 &engine, MicHistograms *local_hists) {
        float phi = angles.coeff(0, k);
        float theta = constants::HALF_PI;
        if (D == 3) theta = angles.coeff(1, k);
        simul_ray_angles_impl(phi, theta, source_pos, energy_0, engine,
                              local_hists);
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
      [&](size_t r, std::mt19937_64 &engine, MicHistograms *local_hists) {
        Vectorf<D> dir = unit_vectors.row(r);
        Eigen::ArrayXf ray_energy = energy_0 * energies.row(r).array();
        simul_ray_impl(dir, source_pos, ray_energy, engine, local_hists);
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
      [&](size_t r, std::mt19937_64 &engine, MicHistograms *local_hists) {
        size_t i = (D == 2) ? r : (r / nb_thetas);
        size_t j = (D == 2) ? 0 : (r % nb_thetas);
        float phi = constants::TWO_PI * static_cast<float>(i) / nb_phis;
        float theta =
            (D == 2) ? constants::HALF_PI
                     : std::acos(2.f * (static_cast<float>(j) / nb_thetas) -
                                 1.f);
        simul_ray_angles_impl(phi, theta, source_pos, energy_0, engine,
                              local_hists);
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
        [&](size_t i, std::mt19937_64 &engine, MicHistograms *local_hists) {
          const float z = (i * offset - 1.f) + offset * 0.5f;
          const float rho = std::sqrt(std::max(0.f, 1.f - z * z));
          const float phi = i * increment;
          const Vectorf<3> dir(std::cos(phi) * rho, std::sin(phi) * rho, z);
          simul_ray_impl(dir, source_pos, energy_0, engine, local_hists);
        });
  } else if constexpr (D == 2) {
    const float offset = constants::TWO_PI / n_rays;
    run_parallel_rays(
        n_rays, num_threads,
        [&](size_t i, std::mt19937_64 &engine, MicHistograms *local_hists) {
          simul_ray_angles_impl(i * offset, 0.f, source_pos, energy_0, engine,
                                local_hists);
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
