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
#include <cstddef>
#include <ctime>
#include <exception>
#include <limits>
#include <mutex>
#include <random>
#include <stack>
#include <stdexcept>
#include <thread>
#include <tuple>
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

  void build_from_walls(const std::vector<Wall> &walls);
};

struct ImageSource
{
  /*
   * A class to hold the information relating to an Image source when running the ISM
   */

  Vectorf<3> loc;
  Eigen::ArrayXf attenuation;
  int order;
  int gen_wall;
  ImageSource *parent;
  VectorXb visible_mics;

  // this is a unit vector from the center of the source pointing
  // in the direction of the path to the microphone
  std::vector<Vectorf<3>> source_direction;

  // This contains the reflection orders with respect to x/y/z axis
  // for the shoebox image source model
  Vectori<3> order_xyz;

  ImageSource(size_t n_bands, size_t n_mics)
    : order(0), gen_wall(-1), parent(NULL)
  {
    loc.setZero();
    attenuation.resize(n_bands);
    attenuation.setOnes();
    source_direction.resize(n_mics);
    visible_mics.setZero(n_mics);
  }

  ImageSource(const Vectorf<3> &_loc, size_t n_bands, size_t n_mics)
    : loc(_loc), order(0), gen_wall(-1), parent(NULL)
  {
    attenuation.resize(n_bands);
    attenuation.setOnes();
    source_direction.resize(n_mics);
    visible_mics.setZero(n_mics);
  }
};

/*
 * Structure for a 3D room as a list of walls
 * with a few sources and microphones around
 */
class Room
{
  public:
    static const int dim = 3;

    std::vector<Wall> walls;
    std::vector<int> obstructing_walls;  // List of obstructing walls
    std::vector<Microphone> microphones;  // The microphones are in the room
    float sound_speed = 343.;  // the speed of sound in the room

    // Flat-array BVH for 3D ray tracing and obstruction queries
    MeshBVH mesh_bvh;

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
    Vectorf<3> shoebox_size;
    Eigen::Array<float, Eigen::Dynamic, 6> shoebox_absorption;
    Eigen::Array<float, Eigen::Dynamic, 6> shoebox_scattering;

    // The number of frequency bands used
    size_t n_bands;
    // 2. A distance after which a ray must have hit at least 1 wall
    float max_dist = 0.;

    // This is a list of image sources
    Eigen::Matrix<float, 3, Eigen::Dynamic> sources;
    Eigen::VectorXi gen_walls;
    Eigen::VectorXi orders;
    Eigen::Matrix<int, 3, Eigen::Dynamic> orders_xyz;
    Eigen::Matrix<float, 3, Eigen::Dynamic> source_directions;
    Eigen::MatrixXf attenuations;

    // This array will get filled by visibility status
    // its size is n_microphones * n_sources
    MatrixXb visible_mics;

    // Flat CSR reflection wall sequences in source->mic propagation order
    // (populated for general rooms; empty for shoebox rooms).
    Eigen::VectorXi wall_seq_data;
    Eigen::VectorXi wall_seq_offsets;

    // Constructor for general rooms
    Room(
        const std::vector<Wall> &_walls,
        const std::vector<int> &_obstructing_walls,
        const std::vector<Microphone> &_microphones,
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
        const Vectorf<3> &_room_size,
        const Eigen::Array<float, Eigen::Dynamic, 6> &_absorption,
        const Eigen::Array<float, Eigen::Dynamic, 6> &_scattering,
        const std::vector<Microphone> &_microphones,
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
        const Vectorf<3> &rs,  // room_size
        const Eigen::Array<float, Eigen::Dynamic, 6> &abs,
        const Eigen::Array<float, Eigen::Dynamic, 6> &scat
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

    void add_mic(const Vectorf<3> &loc)
    {
      microphones.push_back(
          Microphone(loc, n_bands, mic_hist_res * sound_speed, time_thres * sound_speed)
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

    Wall &get_wall(int w) { return walls[w]; }

    // Image source model methods
    int image_source_model(const Vectorf<3> &source_location);

    float get_max_distance();

    std::tuple < Vectorf<3>, int, float > next_wall_hit(
        const Vectorf<3> &start,
        const Vectorf<3> &end,
        bool scattered_ray
        );

    bool scat_ray(
        const Eigen::ArrayXf &transmitted,
        const Wall &wall,
        const Vectorf<3> &prev_last_hit,
        const Vectorf<3> &hit_point,
        float travel_dist
        );

    void simul_ray(
        float phi,
        float theta,
        const Vectorf<3> &source_pos,
        const Eigen::ArrayXf &energy_0
        );

    void simul_ray(
        const Vectorf<3> &ray_direction,
        const Vectorf<3> &source_pos,
        const Eigen::ArrayXf &energy_0
        );

    void ray_tracing(
        const Eigen::Matrix<float, 2, Eigen::Dynamic> &angles,
        const Vectorf<3> &source_pos,
        size_t num_threads = 1
        );

    void ray_tracing(
        const Eigen::Matrix<float, Eigen::Dynamic, 3> &unit_vectors,
        const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> &energies,
        const Vectorf<3> &source_pos,
        size_t num_threads = 1
        );

    void ray_tracing(
        size_t nb_phis,
        size_t nb_thetas,
        const Vectorf<3> &source_pos,
        size_t num_threads = 1
        );

    void ray_tracing(
        size_t n_rays,
        const Vectorf<3> &source_pos,
        size_t num_threads = 1
        );

    bool contains(const Vectorf<3> point);

  private:
    // We need a stack to store the image sources during the algorithm
    std::stack<ImageSource> visible_sources;
    std::vector<int> wall_seq_buf_;
    std::vector<int> wall_seq_off_buf_;

    // A specialized method for the shoebox room case
    int image_source_shoebox(const Vectorf<3> &source);

    // Image source model internal methods
    void image_sources_dfs(ImageSource &is, int max_order);
    bool is_visible_dfs(const Vectorf<3> &p, ImageSource &is, Vectorf<3> &source_direction);
    bool is_obstructed_segment(const Vectorf<3> &start, const Vectorf<3> &end, int ignore_wall) const;
    int fill_sources();

    // 3D BVH and ShoeBox ray query helpers
    std::tuple<Vectorf<3>, int, float> intersect_ray_bvh(
        const Vectorf<3> &origin, const Vectorf<3> &unit_dir, float max_t) const;
    bool is_segment_obstructed_bvh(
        const Vectorf<3> &start, const Vectorf<3> &end) const;
    std::tuple<Vectorf<3>, int, float> intersect_ray_shoebox(
        const Vectorf<3> &start, const Vectorf<3> &unit_dir) const;

    // Thread-safe ray tracing internals
    using MicHistograms = std::vector<std::vector<Histogram2D>>;
    struct RayScratch {
      Eigen::ArrayXf ray_energy;
      Eigen::ArrayXf transmitted;
      Eigen::ArrayXf energy;
      Eigen::ArrayXf scat_trans;
      explicit RayScratch(size_t n_bands)
          : ray_energy(n_bands),
            transmitted(n_bands),
            energy(n_bands),
            scat_trans(n_bands) {}
    };
    bool scat_ray_impl(
        const Eigen::ArrayXf &transmitted,
        const Wall &wall,
        const Vectorf<3> &prev_last_hit,
        const Vectorf<3> &hit_point,
        float travel_dist,
        MicHistograms *local_hists,
        RayScratch &scratch);
    void simul_ray_impl(
        const Vectorf<3> &ray_direction,
        const Vectorf<3> &source_pos,
        const Eigen::ArrayXf &energy_0,
        std::mt19937_64 &rng_engine,
        MicHistograms *local_hists,
        RayScratch &scratch);
    void simul_ray_angles_impl(
        float phi,
        float theta,
        const Vectorf<3> &source_pos,
        const Eigen::ArrayXf &energy_0,
        std::mt19937_64 &rng_engine,
        MicHistograms *local_hists,
        RayScratch &scratch);
    template <typename TraceRayFn>
    void run_parallel_rays(size_t n_rays, size_t num_threads,
                           TraceRayFn &&trace_ray);
};

#include "room.cpp"

#endif // __ROOM_H__
