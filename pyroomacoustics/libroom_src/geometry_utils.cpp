/*
 * Implementation of geometry and triangulation utilities for libroom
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

// Included by geometry_utils.hpp

namespace {

inline float cross_2d(const Eigen::Vector2f &a, const Eigen::Vector2f &b,
                      const Eigen::Vector2f &c) {
  return (b.x() - a.x()) * (c.y() - a.y()) -
         (b.y() - a.y()) * (c.x() - a.x());
}

inline bool point_in_triangle_2d(const Eigen::Vector2f &p,
                                 const Eigen::Vector2f &a,
                                 const Eigen::Vector2f &b,
                                 const Eigen::Vector2f &c, float orient) {
  return orient * cross_2d(a, b, p) >= 0.f &&
         orient * cross_2d(b, c, p) >= 0.f &&
         orient * cross_2d(c, a, p) >= 0.f;
}

}  // namespace

void triangulate_polygon_2d(
    const Eigen::Matrix<float, 2, Eigen::Dynamic> &corners,
    std::vector<Eigen::Vector3i> &triangles) {
  triangles.clear();
  const int n = static_cast<int>(corners.cols());
  if (n < 3) return;

  if (n == 3) {
    triangles.emplace_back(0, 1, 2);
    return;
  }

  // Build active vertex ring, skipping consecutive coincident vertices.
  std::vector<int> ring;
  ring.reserve(n);
  constexpr float dup_tol_sq = 1e-12f;
  for (int i = 0; i < n; ++i) {
    if (ring.empty() ||
        (corners.col(i) - corners.col(ring.back())).squaredNorm() >
            dup_tol_sq) {
      ring.push_back(i);
    }
  }
  while (ring.size() > 2 &&
         (corners.col(ring.front()) - corners.col(ring.back())).squaredNorm() <=
             dup_tol_sq) {
    ring.pop_back();
  }
  if (ring.size() < 3) return;

  // Determine polygon winding orientation (+1 for CCW, -1 for CW).
  float signed_area2 = 0.f;
  for (size_t i = 0; i < ring.size(); ++i) {
    const auto p0 = corners.col(ring[i]);
    const auto p1 = corners.col(ring[(i + 1) % ring.size()]);
    signed_area2 += p0.x() * p1.y() - p1.x() * p0.y();
  }
  const float orient = (signed_area2 >= 0.f) ? 1.f : -1.f;

  triangles.reserve(ring.size() - 2);

  // Ear clipping loop: repeatedly clip a convex ear containing no other vertex.
  while (ring.size() > 3) {
    const size_t m = ring.size();
    bool ear_clipped = false;

    // Pass 0: strict convex ears; Pass 1: allow collinear ears if needed.
    for (int pass = 0; pass < 2 && !ear_clipped; ++pass) {
      const float min_cross = (pass == 0) ? 0.f : -1e-12f;

      for (size_t i = 0; i < m; ++i) {
        const int idx_prev = ring[(i + m - 1) % m];
        const int idx_curr = ring[i];
        const int idx_next = ring[(i + 1) % m];

        const Eigen::Vector2f a = corners.col(idx_prev);
        const Eigen::Vector2f b = corners.col(idx_curr);
        const Eigen::Vector2f c = corners.col(idx_next);

        const float area2 = orient * cross_2d(a, b, c);
        if (pass == 0 ? (area2 <= 0.f) : (area2 < min_cross)) continue;

        bool contains_other = false;
        for (size_t j = 0; j < m; ++j) {
          const int idx_other = ring[j];
          if (idx_other == idx_prev || idx_other == idx_curr ||
              idx_other == idx_next) {
            continue;
          }
          const Eigen::Vector2f q = corners.col(idx_other);
          if ((q - a).squaredNorm() <= dup_tol_sq ||
              (q - b).squaredNorm() <= dup_tol_sq ||
              (q - c).squaredNorm() <= dup_tol_sq) {
            continue;
          }
          if (point_in_triangle_2d(q, a, b, c, orient)) {
            contains_other = true;
            break;
          }
        }

        if (!contains_other) {
          if (area2 > 0.f) {
            triangles.emplace_back(idx_prev, idx_curr, idx_next);
          }
          ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(i));
          ear_clipped = true;
          break;
        }
      }
    }

    if (!ear_clipped) {
      // Degenerate / self-intersecting fallback: fan remaining vertices.
      for (size_t i = 1; i + 1 < ring.size(); ++i) {
        triangles.emplace_back(ring[0], ring[i], ring[i + 1]);
      }
      return;
    }
  }

  if (ring.size() == 3) {
    triangles.emplace_back(ring[0], ring[1], ring[2]);
  }
}

std::tuple<MeshVertices, MeshFaces, Eigen::VectorXi> triangulate_walls(
    const std::vector<Wall<3>> &walls) {
  Eigen::Index total_vertices = 0;
  Eigen::Index max_faces = 0;
  for (const auto &wall : walls) {
    const Eigen::Index n = wall.corners.cols();
    if (n >= 3) {
      total_vertices += n;
      max_faces += n - 2;
    }
  }

  MeshVertices vertices(total_vertices, 3);
  MeshFaces faces(max_faces, 3);
  Eigen::VectorXi face_to_wall(max_faces);

  Eigen::Index v_offset = 0;
  Eigen::Index f_offset = 0;
  std::vector<Eigen::Vector3i> wall_tris;

  for (size_t w = 0; w < walls.size(); ++w) {
    const auto &wall = walls[w];
    const Eigen::Index n = wall.corners.cols();
    if (n < 3) continue;

    vertices.middleRows(v_offset, n) = wall.corners.transpose();

    const int base_v = static_cast<int>(v_offset);
    const int wall_idx = static_cast<int>(w);

    if (n == 3) {
      faces(f_offset, 0) = base_v;
      faces(f_offset, 1) = base_v + 1;
      faces(f_offset, 2) = base_v + 2;
      face_to_wall(f_offset) = wall_idx;
      ++f_offset;
    } else {
      triangulate_polygon_2d(wall.flat_corners, wall_tris);
      for (const auto &tri : wall_tris) {
        faces(f_offset, 0) = base_v + tri[0];
        faces(f_offset, 1) = base_v + tri[1];
        faces(f_offset, 2) = base_v + tri[2];
        face_to_wall(f_offset) = wall_idx;
        ++f_offset;
      }
    }

    v_offset += n;
  }

  if (f_offset < max_faces) {
    faces.conservativeResize(f_offset, Eigen::NoChange);
    face_to_wall.conservativeResize(f_offset);
  }

  return std::make_tuple(std::move(vertices), std::move(faces),
                         std::move(face_to_wall));
}
