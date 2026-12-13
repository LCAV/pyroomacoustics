/* 
 * Definition of the Wall class used in libroom core of pyroomacoustics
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
#ifndef __CWALL_H__
#define __CWALL_H__

#include <random>
#include <string>
#include <Eigen/Dense>

extern float libroom_eps;

#define WALL_ISECT_NONE        -1  // if there is no intersection
#define WALL_ISECT_VALID        0  // if the intersection striclty between the segment endpoints and in the polygon interior
#define WALL_ISECT_VALID_ENDPT  1  // if the intersection is at endpoint of segment
#define WALL_ISECT_VALID_BNDRY  2  // if the intersection is at boundary of polygon
#define ENDPOINT_BOUNDARY       3  // if both the above are true

class Wall
{
  private:
    void init();  // common part of initialization

  public:
    enum Isect {  // The different cases for intersections
      NONE = -1,  // - There is no intersection
      VALID = 0,  // - There is a valid intersection
      ENDPT = 1,  // - The intersection is on the endpoint of the segment
      BNDRY = 2   // - The intersection is on the boundary of the wall
    };

    static const int dim = 3;

    // Wall properties container
    Eigen::ArrayXf absorption;  // the wall absorption coefficient for every freq. band
    Eigen::ArrayXf scatter;  // the wall scattering coefficient for every freq. band
    float average_scatter;  // the average scattering coefficient accross all subbands
    bool does_scatter = false;  // flag that indicates that the wall has non-zero scattering
    std::string name;
    Eigen::ArrayXf transmission;  // computed from absorption as sqrt(1 - a)
    Eigen::ArrayXf energy_reflection;  // computed from absorption as (1 - a)
    
    // Wall geometry properties
    Eigen::Matrix<float, 3, 1>  normal;
    Eigen::Matrix<float, 3, Eigen::Dynamic> corners;

    /* local 2D basis for the plane of the wall */
    Eigen::Matrix<float, 3, 1> origin;
    Eigen::Matrix<float, 3, 2> basis;
    Eigen::Matrix<float, 2, Eigen::Dynamic> flat_corners;

    // Constructor
    Wall(
        const Eigen::Matrix<float, 3, Eigen::Dynamic> &_corners,
        const Eigen::ArrayXf &_absorption,
        const Eigen::ArrayXf &_scatter,
        const std::string &_name
        );
    Wall(
        const Eigen::Matrix<float, 3, Eigen::Dynamic> &_corners,
        const Eigen::ArrayXf &_absorption,
        const Eigen::ArrayXf &_scatter
        ) : Wall(_corners, _absorption, _scatter, "") {}

    // Copy constructor
    Wall(const Wall &w) :
      absorption(w.absorption), scatter(w.scatter), average_scatter(w.average_scatter),
      does_scatter(w.does_scatter), name(w.name), transmission(w.transmission),
      energy_reflection(w.energy_reflection), normal(w.normal), corners(w.corners),
      origin(w.origin), basis(w.basis), flat_corners(w.flat_corners)
    {}

    // public methods
    const Eigen::ArrayXf &get_transmission() const { return transmission; }
    const Eigen::ArrayXf &get_energy_reflection() const { return energy_reflection; }
    size_t get_n_bands() const { return transmission.size(); }

    void broadcast_bands_to(int new_n_bands) {
        int n_bands = get_n_bands();
        if (n_bands == 1 || new_n_bands == 1) {
            // Simple broadcasting.
            absorption = Eigen::ArrayXf::Ones(new_n_bands) * absorption.coeff(0);
            scatter = Eigen::ArrayXf::Ones(new_n_bands) * scatter.coeff(0);
            transmission = Eigen::ArrayXf::Ones(new_n_bands) * transmission.coeff(0);
            energy_reflection = Eigen::ArrayXf::Ones(new_n_bands) * energy_reflection.coeff(0);
         } else {
             throw std::runtime_error("Incompatible bands broadcasting size.");
         }
    }

    float area() const;  // compute the area of the wall
    int intersection(  // compute the intersection of line segment (p1 <-> p2) with wall
        const Vectorf<3> &p1,
        const Vectorf<3> &p2,
        Eigen::Ref<Vectorf<3>> intersection
        ) const;

    int intersects(
        const Vectorf<3> &p1,
        const Vectorf<3> &p2
        ) const;

    int reflect(
        const Vectorf<3> &p,
        Eigen::Ref<Vectorf<3>> p_reflected
        ) const;
    int side(const Vectorf<3> &p) const;
    bool same_as(const Wall & that) const;

    Vectorf<3> normal_reflect(
        const Vectorf<3> &start,
        const Vectorf<3> &hit_point,
        float length) const;

    Vectorf<3> normal_reflect(const Vectorf<3> &incident) const;

    float cosine_angle(   // cosine angle with respect to surface normal
        const Vectorf<3> &p
        ) const;

    Vectorf<3> sample_lambertian_reflection() const;
    Vectorf<3> sample_lambertian_reflection(std::mt19937_64 &engine) const;
}; 

#include "wall.cpp"

#endif // __CWALL_H__
