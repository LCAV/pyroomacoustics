/*
 * Definition of the Room class
 * Copyright (C) 2019  Robin Scheibler, Cyril Cadoux
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * You should have received a copy of the MIT License along with this program. If
 * not, see <https://opensource.org/licenses/MIT>.
 */
#ifndef __ROOM_H__
#define __ROOM_H__

#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <ctime>
#include <exception>
#include <mutex>
#include <random>
#include <stack>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

// Configure tinybvh for fast single-precision 4-wide SIMD flat-array BVH.
#ifndef NO_DOUBLE_PRECISION_SUPPORT
#define NO_DOUBLE_PRECISION_SUPPORT
#endif
#ifndef NO_INDEXED_GEOMETRY
#define NO_INDEXED_GEOMETRY
#endif
#ifndef NO_CUSTOM_GEOMETRY
#define NO_CUSTOM_GEOMETRY
#endif
#ifndef NO_VOXEL_SUPPORT
#define NO_VOXEL_SUPPORT
#endif
#ifndef NO_THREADED_BUILDS
#define NO_THREADED_BUILDS
#endif
#include "tiny_bvh.h"

#include "common.hpp"
#include "geometry_utils.hpp"
#include "microphone.hpp"
#include "wall.hpp"

// Self-contained 4-wide SIMD flat-array BVH for 3D triangulated room meshes.
// Uses NEON on ARM64, SSE on x86_64 (when enabled), and portable scalar
// traversal elsewhere.
struct MeshBVH {
  Eigen::VectorXi face_to_wall;  // maps triangle index -> wall index
  tinybvh::BVH4_CPU bvh;
  bool built = false;

  bool empty() const { return !built || face_to_wall.size() == 0; }

  void build_from_walls(const std::vector<Wall<3>> &walls);
  void build_from_mesh(const MeshVertices &vertices, const MeshFaces &faces,
                       const Eigen::VectorXi &face_to_wall_in, size_t n_walls);
};

struct EmptyMeshBVH {
  bool empty() const { return true; }
};

template<size_t D>
struct ImageSource
{
  /*
   * A class to hold the information relating to an Image source when running the ISM
   */

  Vectorf<D> loc;
  Eigen::ArrayXf attenuation;
  int order;
  int gen_wall;
  ImageSource *parent;
  VectorXb visible_mics;

  // this is a unit vector from the center of the source pointing
  // in the direction of the path to the microphone
  std::vector<Vectorf<D>> source_direction;

  // This contains the reflection orders with respect to x/y/z axis
  // for the shoebox image source model
  Vectori<D> order_xyz;

  ImageSource(size_t n_bands, size_t n_mics)
    : order(0), gen_wall(-1), parent(NULL)
  {
    loc.setZero();
    attenuation.resize(n_bands);
    attenuation.setOnes();
    source_direction.resize(n_mics);
    visible_mics.setZero(n_mics);
  }

  ImageSource(const Vectorf<D> &_loc, size_t n_bands, size_t n_mics)
    : loc(_loc), order(0), gen_wall(-1), parent(NULL)
  {
    attenuation.resize(n_bands);
    attenuation.setOnes();
    source_direction.resize(n_mics);
    visible_mics.setZero(n_mics);
  }
};

/*
 * Structure for a room as a list of walls
 * with a few sources and microphones around
 */
template<size_t D>
class Room
{
  public:
    static const int dim = D;

    std::vector<Wall<D>> walls;
    std::vector<int> obstructing_walls;  // List of obstructing walls
    std::vector<Microphone<D>> microphones;  // The microphones are in the room
    float sound_speed = 343.;  // the speed of sound in the room

    // Flat-array BVH for 3D ray tracing and obstruction queries (empty in 2D)
    std::conditional_t<D == 3, MeshBVH, EmptyMeshBVH> mesh_bvh;

    // Simulation parameters
    int ism_order = 0.;

    // Ray tracing parameters
    float energy_thres = 1e-7;
    float time_thres = 1.;
    float mic_radius = 0.15f;  // receiver radius in meters
    double mic_radius_sq = 0.15f * 0.15f;  // receiver radius in meters
    float mic_hist_res = 0.004;  // in seconds
    bool is_hybrid_sim = true;

    // Special parameters for shoebox rooms
    bool is_shoebox = false;
    Vectorf<D> shoebox_size;
    Eigen::Array<float,Eigen::Dynamic,2*D> shoebox_absorption;
    Eigen::Array<float,Eigen::Dynamic,2*D> shoebox_scattering;

    // The number of frequency bands used
    size_t n_bands;
    // 2. A distance after which a ray must have hit at least 1 wall
    float max_dist = 0.;

    // This is a list of image sources
    Eigen::Matrix<float,D,Eigen::Dynamic> sources;
    Eigen::VectorXi gen_walls;
    Eigen::VectorXi orders;
    Eigen::Matrix<int, D, Eigen::Dynamic> orders_xyz;
    Eigen::Matrix<float, D, Eigen::Dynamic> source_directions;
    Eigen::MatrixXf attenuations;

    // This array will get filled by visibility status
    // its size is n_microphones * n_sources
    MatrixXb visible_mics;

    // Constructor for general rooms with a pre-triangulated mesh
    Room(
        const std::vector<Wall<D>> &_walls,
        const std::vector<int> &_obstructing_walls,
        const MeshVertices &_vertices,
        const MeshFaces &_faces,
        const Eigen::VectorXi &_face_to_wall,
        const std::vector<Microphone<D>> &_microphones,
        float _sound_speed,
        int _ism_order,
        float _energy_thres,
        float _time_thres,
        float _mic_radius,
        float _mic_hist_res,
        bool _is_hybrid_sim
        );

    // Constructor for general rooms
    Room(
        const std::vector<Wall<D>> &_walls,
        const std::vector<int> &_obstructing_walls,
        const std::vector<Microphone<D>> &_microphones,
        float _sound_speed,
        // parameters for the image source model
        int _ism_order,
        // parameters for the ray tracing
        float _energy_thres,
        float _time_thres,
        float _mic_radius,
        float _mic_hist_res,
        bool _is_hybrid_sim
        );

    // Constructor for shoebox rooms
    Room(
        const Vectorf<D> &_room_size,
        const Eigen::Array<float,Eigen::Dynamic,2*D> &_absorption,
        const Eigen::Array<float,Eigen::Dynamic,2*D> &_scattering,
        const std::vector<Microphone<D>> &_microphones,
        float _sound_speed,
        // parameters for the image source model
        int _ism_order,
        // parameters for the ray tracing
        float _energy_thres,
        float _time_thres,
        float _mic_radius,
        float _mic_hist_res,
        bool _is_hybrid_sim
        );

    void make_shoebox_walls(
        const Vectorf<D> &rs,  // room_size
        const Eigen::Array<float,Eigen::Dynamic,2*D> &abs,
        const Eigen::Array<float,Eigen::Dynamic,2*D> &scat
        );

    void init();

    void set_params(
        float _sound_speed,
        int _ism_order,
        float _energy_thres,
        float _time_thres,
        float _mic_radius,
        float _mic_hist_res,
        bool _is_hybrid_sim
        )
    {
      sound_speed = _sound_speed;
      ism_order = _ism_order;
      energy_thres = _energy_thres;
      time_thres = _time_thres;
      mic_radius = _mic_radius;
      mic_radius_sq = _mic_radius * _mic_radius;
      mic_hist_res = _mic_hist_res;
      is_hybrid_sim = _is_hybrid_sim;
    }

    void set_is_hybrid_sim(bool state) { is_hybrid_sim = state; }
    bool get_is_hybrid_sim() { return is_hybrid_sim; }

    void add_mic(const Vectorf<D> &loc)
    {
      microphones.push_back(
          Microphone<D>(loc, n_bands, mic_hist_res * sound_speed, time_thres * sound_speed)
          );
    }

    void reset_mics()
    {
      for (auto mic = microphones.begin() ; mic != microphones.end() ; ++mic)
        mic->reset();
    }

    void broadcast_bands_to(int new_n_bands)
    {
      /* If the number of bands is 1, this function will copy the value over
       * the given number of bands
       */
      n_bands = new_n_bands;
      // Walls
      for (auto wall = walls.begin() ; wall != walls.end() ; ++wall)
        wall->broadcast_bands_to(new_n_bands);
      // Microphones: resets and resizes the histograms to have new_n_bands.
      for (auto mic = microphones.begin() ; mic != microphones.end() ; ++mic)
        mic->reset(new_n_bands);
    }

    Wall<D> &get_wall(int w) { return walls[w]; }

    // Image source model methods
    int image_source_model(const Vectorf<D> &source_location);

    float get_max_distance();

    std::tuple < Vectorf<D>, int, float > next_wall_hit(
        const Vectorf<D> &start,
        const Vectorf<D> &end,
        bool scattered_ray
        );

    bool scat_ray(
        const Eigen::ArrayXf &transmitted,
        const Wall<D> &wall,
        const Vectorf<D> &prev_last_hit,
        const Vectorf<D> &hit_point,
        float travel_dist
        );

    void simul_ray(
        float phi,
        float theta,
        const Vectorf<D> &source_pos,
        const Eigen::ArrayXf &energy_0
        );

    void simul_ray(
        const Vectorf<D> &ray_direction,
        const Vectorf<D> &source_pos,
        const Eigen::ArrayXf &energy_0
        );

    void ray_tracing(
        const Eigen::Matrix<float,D-1,Eigen::Dynamic> &angles,
        const Vectorf<D> &source_pos,
        size_t num_threads = 1
        );

    void ray_tracing(
        const Eigen::Matrix<float,Eigen::Dynamic,D> &unit_vectors,
        const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> &energies,
        const Vectorf<D> &source_pos,
        size_t num_threads = 1
        );

    void ray_tracing(
        size_t nb_phis,
        size_t nb_thetas,
        const Vectorf<D> &source_pos,
        size_t num_threads = 1
        );

    void ray_tracing(
        size_t n_rays,
        const Vectorf<D> &source_pos,
        size_t num_threads = 1
        );

    bool contains(const Vectorf<D> point);

  private:
    // We need a stack to store the image sources during the algorithm
    std::stack<ImageSource<D>> visible_sources;

    // A specialized method for the shoebox room case
    int image_source_shoebox(const Vectorf<D> &source);

    // Image source model internal methods
    void image_sources_dfs(ImageSource<D> &is, int max_order);
    bool is_visible_dfs(const Vectorf<D> &p, ImageSource<D> &is, Vectorf<D> &source_direction);
    bool is_obstructed_segment(const Vectorf<D> &start, const Vectorf<D> &end, int ignore_wall) const;
    int fill_sources();

    // 3D BVH ray query helpers
    std::tuple<Vectorf<3>, int, float> intersect_ray_bvh(
        const Vectorf<3> &origin, const Vectorf<3> &unit_dir, float max_t) const;
    bool is_segment_obstructed_bvh(
        const Vectorf<3> &start, const Vectorf<3> &end) const;

    // Thread-safe ray tracing internals
    using MicHistograms = std::vector<std::vector<Histogram2D>>;
    bool scat_ray_impl(
        const Eigen::ArrayXf &transmitted,
        const Wall<D> &wall,
        const Vectorf<D> &prev_last_hit,
        const Vectorf<D> &hit_point,
        float travel_dist,
        MicHistograms *local_hists);
    void simul_ray_impl(
        const Vectorf<D> &ray_direction,
        const Vectorf<D> &source_pos,
        const Eigen::ArrayXf &energy_0,
        std::mt19937_64 &rng_engine,
        MicHistograms *local_hists);
    void simul_ray_angles_impl(
        float phi,
        float theta,
        const Vectorf<D> &source_pos,
        const Eigen::ArrayXf &energy_0,
        std::mt19937_64 &rng_engine,
        MicHistograms *local_hists);
    template <typename TraceRayFn>
    void run_parallel_rays(size_t n_rays, size_t num_threads,
                           TraceRayFn &&trace_ray);
};

#include "room.cpp"

#endif // __ROOM_H__
