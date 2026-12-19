/*
 * Python bindings for libroom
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

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Eigen/Dense>
#include <cstdint>
#include <string>
#include <vector>

#define TINYBVH_IMPLEMENTATION

#include "common.hpp"
#include "geometry.hpp"
#include "geometry_utils.hpp"
#include "microphone.hpp"
#include "random.hpp"
#include "rir_builder.hpp"
#include "room.hpp"
#include "scene_geometry.hpp"
#include "wall.hpp"

namespace py = pybind11;

float libroom_eps = 1e-5;  // epsilon is set to 0.1 millimeter (100 um)

PYBIND11_MODULE(libroom, m) {
  m.doc() =
      "Libroom room simulation extension plugin";  // optional module docstring
                                                   //
  m.def("set_rng_seed", &rng::set_seed, "Sets the seed for the internal C++ random number generator.");

  // The 3D Room class
  py::class_<Room>(m, "Room")
      .def(py::init<const std::vector<Wall> &, const std::vector<int> &,
                    const std::vector<Microphone> &, float, int, float,
                    float, float, float, bool>())
      .def(py::init<const Vectorf<3> &,
                    const Eigen::Array<float, Eigen::Dynamic, 6> &,
                    const Eigen::Array<float, Eigen::Dynamic, 6> &,
                    const std::vector<Microphone> &, float, int, float,
                    float, float, float, bool>())
      .def("set_params", &Room::set_params)
      .def("add_mic", &Room::add_mic)
      .def("reset_mics", &Room::reset_mics)
      .def("broadcast_bands_to", &Room::broadcast_bands_to)
      .def("image_source_model", &Room::image_source_model)
      .def("get_wall", &Room::get_wall)
      .def("get_max_distance", &Room::get_max_distance)
      .def("next_wall_hit", &Room::next_wall_hit)
      .def("scat_ray", &Room::scat_ray)
      .def("simul_ray",
           (void (Room::*)(float phi, float theta,
                              const Vectorf<3> &source_pos, const Eigen::ArrayXf &energy_0)) &
               Room::simul_ray)
      .def("simul_ray",
           (void (Room::*)(const Vectorf<3> &ray_direction,
                              const Vectorf<3> &source_pos, const Eigen::ArrayXf &energy_0)) &
               Room::simul_ray)
      .def("ray_tracing",
           (void (Room::*)(
               const Eigen::Matrix<float, 2, Eigen::Dynamic> &angles,
               const Vectorf<3> &source_pos, size_t num_threads)) &
               Room::ray_tracing,
           py::arg("angles"), py::arg("source_pos"), py::arg("num_threads") = 1,
           py::call_guard<py::gil_scoped_release>())
      .def("ray_tracing",
           (void (Room::*)(
               const Eigen::Matrix<float, Eigen::Dynamic, 3> &vectors,
               const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> &energies,
               const Vectorf<3> &source_pos, size_t num_threads)) &
               Room::ray_tracing,
           py::arg("vectors"), py::arg("energies"), py::arg("source_pos"),
           py::arg("num_threads") = 1, py::call_guard<py::gil_scoped_release>())
      .def("ray_tracing",
           (void (Room::*)(size_t nb_phis, size_t nb_thetas,
                              const Vectorf<3> &source_pos,
                              size_t num_threads)) &
               Room::ray_tracing,
           py::arg("nb_phis"), py::arg("nb_thetas"), py::arg("source_pos"),
           py::arg("num_threads") = 1, py::call_guard<py::gil_scoped_release>())
      .def("ray_tracing",
           (void (Room::*)(size_t nb_rays, const Vectorf<3> &source_pos,
                              size_t num_threads)) &
               Room::ray_tracing,
           py::arg("nb_rays"), py::arg("source_pos"),
           py::arg("num_threads") = 1, py::call_guard<py::gil_scoped_release>())
      .def("contains", &Room::contains)
      .def_property("is_hybrid_sim", &Room::get_is_hybrid_sim,
                    &Room::set_is_hybrid_sim)
      .def_property_readonly_static("dim",
                                    [](py::object /* self */) { return 3; })
      .def_readonly("walls", &Room::walls)
      .def_readonly("sources", &Room::sources)
      .def_readonly("orders", &Room::orders)
      .def_readonly("orders_xyz", &Room::orders_xyz)
      .def_readonly("source_directions", &Room::source_directions)
      .def_readonly("attenuations", &Room::attenuations)
      .def_readonly("gen_walls", &Room::gen_walls)
      .def_readonly("visible_mics", &Room::visible_mics)
      .def_readonly("wall_seq_data", &Room::wall_seq_data)
      .def_readonly("wall_seq_offsets", &Room::wall_seq_offsets)
      .def_readonly("obstructing_walls", &Room::obstructing_walls)
      .def_readonly("microphones", &Room::microphones)
      .def_readonly("max_dist", &Room::max_dist);

  // The Wall class
  py::class_<Wall> wall_cls(m, "Wall");

  wall_cls
      .def(py::init<const Eigen::Matrix<float, 3, Eigen::Dynamic> &,
                    const Eigen::ArrayXf &, const Eigen::ArrayXf &,
                    const std::string &>(),
           py::arg("corners"), py::arg("absorption") = Eigen::ArrayXf::Zero(1),
           py::arg("scattering") = Eigen::ArrayXf::Zero(1),
           py::arg("name") = "")
      .def("area", &Wall::area)
      .def("intersection", &Wall::intersection)
      .def("intersects", &Wall::intersects)
      .def("side", &Wall::side)
      .def("reflect", &Wall::reflect)
      .def("normal_reflect",
           (Vectorf<3>(Wall::*)(const Vectorf<3> &, const Vectorf<3> &,
                                   float) const) &
               Wall::normal_reflect)
      .def("normal_reflect",
           (Vectorf<3>(Wall::*)(const Vectorf<3> &) const) &
               Wall::normal_reflect)
      .def("sample_lambertian_reflection",
           py::overload_cast<>(&Wall::sample_lambertian_reflection,
                               py::const_))
      .def("same_as", &Wall::same_as)
      .def_property_readonly_static("dim",
                                    [](py::object /* self */) { return 3; })
      .def_readwrite("absorption", &Wall::absorption)
      .def_readwrite("scatter", &Wall::scatter)
      .def_readwrite("name", &Wall::name)
      .def_readonly("corners", &Wall::corners)
      .def_readonly("origin", &Wall::origin)
      .def_readonly("normal", &Wall::normal)
      .def_readonly("basis", &Wall::basis)
      .def_readonly("flat_corners", &Wall::flat_corners);

  py::enum_<Wall::Isect>(wall_cls, "Isect")
      .value("NONE", Wall::Isect::NONE)
      .value("VALID", Wall::Isect::VALID)
      .value("ENDPT", Wall::Isect::ENDPT)
      .value("BNDRY", Wall::Isect::BNDRY)
      .export_values();

  // The different wall intersection cases
  m.attr("WALL_ISECT_NONE") = WALL_ISECT_NONE;
  m.attr("WALL_ISECT_VALID") = WALL_ISECT_VALID;
  m.attr("WALL_ISECT_VALID_ENDPT") = WALL_ISECT_VALID_ENDPT;
  m.attr("WALL_ISECT_VALID_BNDRY") = WALL_ISECT_VALID_BNDRY;

  // The microphone class
  py::class_<Microphone>(m, "Microphone")
    .def(py::init<const Vectorf<3> &, int, float, float>())
    .def("set_directions", &Microphone::set_directions)
    .def("make_omnidirectional", &Microphone::make_omni)
    .def("log_histogram", (void(Microphone::*)(float, const Eigen::ArrayXf &, const Vectorf<3> &))&Microphone::log_histogram)
    .def_readonly("loc", &Microphone::loc)
    .def_readonly("histograms", &Microphone::histograms)
    ;

  // The 2D histogram class
  py::class_<Histogram2D>(m, "Histogram2D")
      .def(py::init<int, int>())
      .def("log", &Histogram2D::log)
      .def("bin", &Histogram2D::bin)
      .def("get_hist", &Histogram2D::get_hist)
      .def("get_counts", &Histogram2D::get_counts)
      .def("reset", &Histogram2D::reset);

  // Structure to hold detector hit information
  py::class_<Hit>(m, "Hit")
      .def(py::init<int>())
      .def(py::init<const float, const Eigen::ArrayXf &>())
      .def_readonly("transmitted", &Hit::transmitted)
      .def_readonly("distance", &Hit::distance);

  // getter and setter for geometric epsilon
  m.def("set_eps", [](const float &eps) {
    libroom_eps = eps; });
  m.def("get_eps", []() {
    return libroom_eps; });

  // Routines for the geometry packages
  m.def("ccw3p", &ccw3p, "Determines the orientation of three points");

  m.def("check_intersection_2d_segments", &check_intersection_2d_segments,
        "A function that checks if two line segments intersect");

  m.def("intersection_2d_segments", &intersection_2d_segments,
        "A function that finds the intersection of two line segments");

  m.def("intersection_3d_segment_plane", &intersection_3d_segment_plane,
        "A function that finds the intersection between a line segment and a "
        "plane");

  m.def("cross", &cross, "Cross product of two 3D vectors");

  m.def("is_inside_2d_polygon", &is_inside_2d_polygon,
        "Checks if a 2D point lies in or out of a planar polygon");

  m.def("area_2d_polygon", &area_2d_polygon,
        "Compute the signed area of a planar polygon");

  m.def("cos_angle_between", &cos_angle_between,
        "Computes the angle between two 2D or 3D vectors");

  m.def("dist_line_point", &dist_line_point,
      "Computes the distance between a point and an infinite line");

  m.def("rir_builder", &rir_builder, "RIR builder");
  m.def("delay_sum", &delay_sum, "Delay and sum");
  m.def("directional_delay_sum", &directional_delay_sum,
        "Indexed directional delay and sum", py::arg("response"),
        py::arg("dir_indices"), py::arg("delays"), py::arg("scales"),
        py::arg("output"), py::arg("num_threads") = 1);
  m.def("sample_directional_cdf", &sample_directional_cdf,
        "Sample directional bin indices from a column-wise energy histogram",
        py::arg("hist"), py::arg("bins"), py::arg("z"));
  m.def("fractional_delay", &fractional_delay, "Fractional delays");
  m.def("vdl_render", &vdl_render,
        "Kaiser-windowed sinc Variable Delay Line (VDL) renderer",
        py::arg("signals"), py::arg("signal_indices"), py::arg("delays"),
        py::arg("gains"), py::arg("hop_samples"), py::arg("output"),
        py::arg("vdl_taps") = 16, py::arg("lut_phases") = 1024,
        py::arg("num_threads") = 1);

  m.def("triangulate_walls", &triangulate_walls,
        "Triangulates a set of walls into a mesh");

  // Stateless 3D simulation engine types
  py::class_<DirectionGrid>(m, "DirectionGrid")
      .def(py::init<>())
      .def(py::init<const MatrixXf &>(), py::arg("directions"))
      .def_readonly("n_dirs", &DirectionGrid::n_dirs);

  py::class_<MicSpec3D>(m, "MicSpec3D")
      .def(py::init<const Vectorf<3> &>(), py::arg("loc"))
      .def(py::init<const Vectorf<3> &, const MatrixXf &>(), py::arg("loc"),
           py::arg("directions"))
      .def(py::init<const Vectorf<3> &, const DirectionGrid &>(),
           py::arg("loc"), py::arg("direction_grid"))
      .def(py::init<const Vectorf<3> &, const DirectionGrid &,
                    const Eigen::Matrix3f &>(),
           py::arg("loc"), py::arg("direction_grid"), py::arg("inv_rotation"))
      .def_readonly("loc", &MicSpec3D::loc)
      .def_readonly("n_dirs", &MicSpec3D::n_dirs);

  py::class_<RTParams>(m, "RTParams")
      .def(py::init<float, float, float, float, float, bool, int>(),
           py::arg("sound_speed") = 343.f, py::arg("energy_thres") = 1e-7f,
           py::arg("time_thres") = 10.f, py::arg("receiver_radius") = 0.5f,
           py::arg("hist_bin_size") = 0.004f, py::arg("is_hybrid_sim") = true,
           py::arg("ism_order") = 0)
      .def_readwrite("sound_speed", &RTParams::sound_speed)
      .def_readwrite("energy_thres", &RTParams::energy_thres)
      .def_readwrite("time_thres", &RTParams::time_thres)
      .def_readwrite("receiver_radius", &RTParams::receiver_radius)
      .def_readwrite("hist_bin_size", &RTParams::hist_bin_size)
      .def_readwrite("is_hybrid_sim", &RTParams::is_hybrid_sim)
      .def_readwrite("ism_order", &RTParams::ism_order);

  py::class_<ISMResult>(m, "ISMResult")
      .def_readonly("n_images", &ISMResult::n_images)
      .def_readonly("images", &ISMResult::images)
      .def_readonly("orders", &ISMResult::orders)
      .def_readonly("orders_xyz", &ISMResult::orders_xyz)
      .def_readonly("gen_walls", &ISMResult::gen_walls)
      .def_readonly("attenuations", &ISMResult::attenuations)
      .def_readonly("visible_mics", &ISMResult::visible_mics)
      .def_readonly("source_directions", &ISMResult::source_directions)
      .def_readonly("wall_seq_data", &ISMResult::wall_seq_data)
      .def_readonly("wall_seq_offsets", &ISMResult::wall_seq_offsets);

  py::class_<RTResult>(m, "RTResult")
      .def_readonly("band_histograms", &RTResult::band_histograms)
      .def_readonly("dir_histograms", &RTResult::dir_histograms);

  py::class_<PathVisibilityResult>(m, "PathVisibilityResult")
      .def_readonly("visible", &PathVisibilityResult::visible)
      .def_readonly("src_depart_dirs", &PathVisibilityResult::src_depart_dirs)
      .def_readonly("mic_arrive_dirs", &PathVisibilityResult::mic_arrive_dirs);

  py::class_<Geometry>(m, "Geometry")
      .def(py::init<const std::vector<Wall> &, bool>(), py::arg("walls"),
           py::arg("is_convex") = false)
      .def(py::init<const Vectorf<3> &,
                    const Eigen::Array<float, Eigen::Dynamic, 6> &,
                    const Eigen::Array<float, Eigen::Dynamic, 6> &>(),
           py::arg("room_size"), py::arg("absorption"), py::arg("scattering"))
      .def_property_readonly_static("dim", [](py::object) { return 3; })
      .def_property_readonly("walls", &Geometry::walls)
      .def_property_readonly("is_convex", &Geometry::is_convex)
      .def_property_readonly("is_shoebox", &Geometry::is_shoebox)
      .def_property_readonly("shoebox_size", &Geometry::shoebox_size)
      .def_property_readonly("n_bands", &Geometry::n_bands)
      .def_property_readonly("max_dist", &Geometry::max_dist)
      .def_property_readonly("bbox_min", &Geometry::bbox_min)
      .def_property_readonly("bbox_max", &Geometry::bbox_max)
      .def("contains", &Geometry::contains, py::arg("point"),
           py::arg("include_borders") = true,
           py::call_guard<py::gil_scoped_release>())
      .def("image_source_model", &Geometry::image_source_model,
           py::arg("source"), py::arg("mic_locs"), py::arg("max_order"),
           py::arg("is_hybrid_sim") = false, py::arg("num_threads") = 1,
           py::call_guard<py::gil_scoped_release>())
      .def("check_path_visibility", &Geometry::check_path_visibility,
           py::arg("src_positions"), py::arg("mic_positions"),
           py::arg("wall_seq_data"), py::arg("wall_seq_offsets"),
           py::arg("num_threads") = 1,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "ray_tracing",
          static_cast<RTResult (Geometry::*)(
              const Vectorf<3> &, const std::vector<MicSpec3D> &,
              const Eigen::Ref<const RowMatrixX3f> &,
              const Eigen::Ref<const RowMatrixXf> &,
              const RTParams &, size_t, std::uint64_t) const>(
              &Geometry::ray_tracing),
          py::arg("source_pos"), py::arg("mics"), py::arg("unit_vectors"),
          py::arg("energies"), py::arg("params"), py::arg("num_threads") = 1,
          py::arg("seed") = 0, py::call_guard<py::gil_scoped_release>())
      .def("ray_tracing",
           static_cast<RTResult (Geometry::*)(
               const Vectorf<3> &, const std::vector<MicSpec3D> &, size_t,
               const RTParams &, size_t, std::uint64_t) const>(
               &Geometry::ray_tracing),
           py::arg("source_pos"), py::arg("mics"), py::arg("n_rays"),
           py::arg("params"), py::arg("num_threads") = 1, py::arg("seed") = 0,
           py::call_guard<py::gil_scoped_release>());
}
