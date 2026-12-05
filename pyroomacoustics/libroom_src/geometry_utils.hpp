/*
 * Geometry and triangulation utilities for libroom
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

#ifndef __GEOMETRY_UTILS_H__
#define __GEOMETRY_UTILS_H__

#include <Eigen/Dense>
#include <tuple>
#include <vector>

#include "common.hpp"
#include "wall.hpp"

using MeshVertices = Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor>;
using MeshFaces = Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>;

/**
 * @brief Triangulates a simple 2D polygon (convex or non-convex) using ear
 * clipping.
 *
 * @param corners 2 x N matrix of 2D polygon vertices in cyclic order.
 * @param triangles Output list of index triplets referencing columns of corners.
 */
void triangulate_polygon_2d(
    const Eigen::Matrix<float, 2, Eigen::Dynamic> &corners,
    std::vector<Eigen::Vector3i> &triangles);

/**
 * @brief Triangulates a list of 3D planar walls into a triangle mesh.
 *
 * Supports both convex and non-convex polygonal walls.
 *
 * @param walls Vector of 3D Wall objects.
 * @return std::tuple<MeshVertices, MeshFaces, Eigen::VectorXi>
 *         - vertices: Row-major (n_vertices x 3) vertex coordinate matrix.
 *         - faces: Row-major (n_faces x 3) triangle vertex index matrix.
 *         - face_to_wall: Length-n_faces vector mapping each face to its wall
 *           index.
 */
std::tuple<MeshVertices, MeshFaces, Eigen::VectorXi> triangulate_walls(
    const std::vector<Wall<3>> &walls);

#include "geometry_utils.cpp"

#endif  // __GEOMETRY_UTILS_H__
