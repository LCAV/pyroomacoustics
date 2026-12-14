# 3D room geometry and mesh validation & outward-normal orientation
# Copyright (C) 2026  Robin Scheibler
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# You should have received a copy of the MIT License along with this program. If
# not, see <https://opensource.org/licenses/MIT>.
"""Geometry and triangular mesh validation and outward-normal orientation."""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .. import libroom


@dataclass(frozen=True)
class GeometryValidationReport:
    """
    Diagnostic report produced by :py:meth:`RoomGeometry.validate`,
    :py:func:`validate_mesh`, or :py:func:`validate_walls`.

    Attributes
    ----------
    is_valid : bool
        ``True`` if all requested geometric checks passed.
    is_watertight : bool
        ``True`` if the boundary has no open edges / leaks.
    is_manifold : bool
        ``True`` if no edge is shared by more than two faces/walls.
    is_oriented_outward : bool
        ``True`` if all walls/faces are consistently oriented with normals
        pointing outward from the acoustic air volume.
    volume : float
        Signed enclosed volume in cubic meters (positive for outward normals).
    n_walls : int
        Total number of walls or triangular faces checked.
    n_components : int
        Number of topologically connected surface components.
    n_boundary_edges : int
        Number of unpaired open boundary edges (0 for watertight surfaces).
    n_non_manifold_edges : int
        Number of edges shared by 3 or more faces/walls.
    degenerate_walls : tuple of int
        Indices of zero-area or vertex-degenerate walls/faces.
    non_planar_walls : tuple of int
        Indices of polygon walls whose vertices deviate from a common plane.
    duplicate_walls : tuple of (int, int)
        Pairs of wall/face indices sharing the exact same vertex set.
    inward_walls : tuple of int
        Indices of walls/faces whose normals point inward into the room.
    inconsistent_edges : int
        Number of manifold interior edges where adjacent faces have conflicting
        winding directions.
    errors : tuple of str
        Human-readable descriptions of every validation failure.
    warnings : tuple of str
        Non-fatal diagnostic notes (e.g., T-junctions, multi-component shells).
    """

    is_valid: bool
    is_watertight: bool
    is_manifold: bool
    is_oriented_outward: bool
    volume: float
    n_walls: int
    n_components: int
    n_boundary_edges: int
    n_non_manifold_edges: int
    degenerate_walls: Tuple[int, ...]
    non_planar_walls: Tuple[int, ...]
    duplicate_walls: Tuple[Tuple[int, int], ...]
    inward_walls: Tuple[int, ...]
    inconsistent_edges: int
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...] = ()

    def raise_if_invalid(self) -> None:
        """Raise ``ValueError`` summarizing all failures if ``not self.is_valid``."""
        if not self.is_valid:
            bullet_list = "\n  - ".join(self.errors)
            raise ValueError(f"Invalid 3D room geometry:\n  - {bullet_list}")


def _weld_exact(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map exact duplicate rows of ``vertices`` (V, 3) to canonical vertex IDs."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    # Normalize -0.0 to +0.0 so bitwise equality matches numerical equality.
    verts = verts + 0.0
    row_view = verts.view(np.dtype((np.void, verts.dtype.itemsize * 3))).ravel()
    _, first_idx, inverse = np.unique(row_view, return_index=True, return_inverse=True)
    return verts[first_idx], inverse.astype(np.int64, copy=False)


def _weld_tolerance(
    unique_verts: np.ndarray, inverse: np.ndarray, tol: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge vertices within Euclidean distance ``tol`` using cKDTree + union-find."""
    n = unique_verts.shape[0]
    if n == 0 or tol <= 0.0:
        return unique_verts, inverse

    tree = cKDTree(unique_verts)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    if pairs.shape[0] == 0:
        return unique_verts, inverse

    parent = np.arange(n, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b in pairs:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([_find(i) for i in range(n)], dtype=np.int64)
    uniq_roots, remap = np.unique(roots, return_inverse=True)
    return unique_verts[uniq_roots], remap[inverse].astype(np.int64, copy=False)


def _analyze_edges_vectorized(
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_face: np.ndarray,
    n_verts: int,
) -> Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Analyze directed half-edges ``(edge_u[k] -> edge_v[k])`` belonging to ``edge_face[k]``.

    Returns
    -------
    n_boundary : int
    n_non_manifold : int
    n_inconsistent : int
    adj_f0 : ndarray of int64
    adj_f1 : ndarray of int64
    adj_same_dir : ndarray of bool
        True where ``adj_f0`` and ``adj_f1`` traverse the shared edge in the
        SAME direction (meaning one of them has flipped winding relative to the other).
    boundary_edge_indices : ndarray of int64
        Indices into ``edge_u`` / ``edge_v`` of unpaired boundary half-edges.
    """
    n_he = edge_u.shape[0]
    if n_he == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_b = np.zeros(0, dtype=bool)
        return 0, 0, 0, empty_i, empty_i, empty_b, empty_i

    u_min = np.minimum(edge_u, edge_v)
    v_max = np.maximum(edge_u, edge_v)
    forward = edge_u < edge_v

    # Pack undirected edge (u_min, v_max) into a single int64 key when safe.
    if n_verts < 2_000_000_000:
        keys = u_min * np.int64(n_verts) + v_max
        order = np.argsort(keys, kind="mergesort")
        s_keys = keys[order]
        change = np.empty(n_he + 1, dtype=bool)
        change[0] = True
        change[-1] = True
        change[1:-1] = s_keys[1:] != s_keys[:-1]
    else:
        order = np.lexsort((v_max, u_min))
        su = u_min[order]
        sv = v_max[order]
        change = np.empty(n_he + 1, dtype=bool)
        change[0] = True
        change[-1] = True
        change[1:-1] = (su[1:] != su[:-1]) | (sv[1:] != sv[:-1])

    starts = np.flatnonzero(change[:-1])
    counts = np.diff(np.flatnonzero(change))

    boundary_mask = counts == 1
    manifold_mask = counts == 2
    non_manifold_mask = counts > 2

    n_boundary = int(np.sum(boundary_mask))
    n_non_manifold = int(np.sum(non_manifold_mask))
    boundary_edge_indices = order[starts[boundary_mask]]

    m_starts = starts[manifold_mask]
    idx0 = order[m_starts]
    idx1 = order[m_starts + 1]
    adj_f0 = edge_face[idx0]
    adj_f1 = edge_face[idx1]
    # Opposite directions (forward0 != forward1) are consistent; equal directions conflict.
    adj_same_dir = forward[idx0] == forward[idx1]
    # Ignore degenerate self-edges on the same face when counting adjacency.
    distinct = adj_f0 != adj_f1
    adj_f0 = adj_f0[distinct]
    adj_f1 = adj_f1[distinct]
    adj_same_dir = adj_same_dir[distinct]
    n_inconsistent = int(np.sum(adj_same_dir))

    return (
        n_boundary,
        n_non_manifold,
        n_inconsistent,
        adj_f0,
        adj_f1,
        adj_same_dir,
        boundary_edge_indices,
    )


def _bfs_orient_components(
    n_faces: int,
    adj_f0: np.ndarray,
    adj_f1: np.ndarray,
    adj_same_dir: np.ndarray,
) -> Tuple[List[np.ndarray], np.ndarray, List[int]]:
    """
    Partition faces into connected components across manifold edges and compute
    a consistent relative flip parity ``flips[f] in {0, 1}`` per component via BFS.

    Returns
    -------
    components : list of ndarray of int64
    flips : ndarray of int8, shape (n_faces,)
    non_orientable_components : list of int
        Indices into ``components`` that contain an odd orientation-reversing cycle.
    """
    neighbors: List[List[Tuple[int, int]]] = [[] for _ in range(n_faces)]
    for f0, f1, same in zip(adj_f0.tolist(), adj_f1.tolist(), adj_same_dir.tolist()):
        s = 1 if same else 0
        neighbors[f0].append((f1, s))
        neighbors[f1].append((f0, s))

    visited = np.zeros(n_faces, dtype=bool)
    flips = np.zeros(n_faces, dtype=np.int8)
    components: List[np.ndarray] = []
    non_orientable: List[int] = []

    for seed in range(n_faces):
        if visited[seed]:
            continue
        comp_idx = len(components)
        comp: List[int] = []
        queue = deque([seed])
        visited[seed] = True
        flips[seed] = 0
        orientable = True

        while queue:
            u = queue.popleft()
            comp.append(u)
            fu = int(flips[u])
            for v, same in neighbors[u]:
                expected = fu ^ same
                if not visited[v]:
                    visited[v] = True
                    flips[v] = expected
                    queue.append(v)
                elif int(flips[v]) != expected:
                    orientable = False

        components.append(np.array(comp, dtype=np.int64))
        if not orientable:
            non_orientable.append(comp_idx)

    return components, flips, non_orientable


def _mesh_signed_volume(
    verts: np.ndarray,
    faces: np.ndarray,
    face_indices: Optional[np.ndarray] = None,
    flips: Optional[np.ndarray] = None,
) -> float:
    """Translation-invariant signed volume of a triangle mesh (or subset of faces)."""
    f = faces if face_indices is None else faces[face_indices]
    if f.shape[0] == 0:
        return 0.0
    v_ref = verts[f[0, 0]]
    v0 = verts[f[:, 0]] - v_ref
    v1 = verts[f[:, 1]] - v_ref
    v2 = verts[f[:, 2]] - v_ref
    signed6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    if flips is not None:
        sub_flips = flips if face_indices is None else flips[face_indices]
        signed6 = np.where(sub_flips != 0, -signed6, signed6)
    return float(np.sum(signed6) / 6.0)


def _point_in_triangle_shell(
    point: np.ndarray,
    verts: np.ndarray,
    shell_faces: np.ndarray,
) -> bool:
    """
    Exact float64 ray-parity test for whether ``point`` lies strictly inside a
    closed triangle shell (used only to compute nesting depth of multi-shell rooms).
    """
    v0 = verts[shell_faces[:, 0]]
    v1 = verts[shell_faces[:, 1]]
    v2 = verts[shell_faces[:, 2]]

    # Quick AABB reject.
    p_min = np.minimum(np.minimum(v0, v1), v2).min(axis=0)
    p_max = np.maximum(np.maximum(v0, v1), v2).max(axis=0)
    if np.any(point < p_min - 1e-9) or np.any(point > p_max + 1e-9):
        return False

    e1 = v1 - v0
    e2 = v2 - v0
    tvec = point[None, :] - v0

    # Deterministic irrational ray directions to avoid edge/vertex degeneracies.
    rng = np.random.default_rng(20260401)
    eps_det = 1e-12
    edge_tol = 1e-7

    for _ in range(32):
        d = rng.standard_normal(3)
        norm_d = float(np.linalg.norm(d))
        if norm_d < 1e-6:
            continue
        d /= norm_d

        pvec = np.cross(d[None, :], e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        non_parallel = np.abs(det) > eps_det
        if not np.any(non_parallel):
            continue

        inv_det = np.zeros_like(det)
        inv_det[non_parallel] = 1.0 / det[non_parallel]

        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        qvec = np.cross(tvec, e1)
        v = np.einsum("ij,j->i", qvec, d) * inv_det
        t = np.einsum("ij,ij->i", e2, qvec) * inv_det

        # Candidate hits in front of ray origin.
        in_front = non_parallel & (t > 1e-9)
        near_tri = (
            in_front & (u >= -edge_tol) & (v >= -edge_tol) & (u + v <= 1.0 + edge_tol)
        )
        # If ray grazes a triangle edge/vertex, pick another direction.
        grazing = near_tri & (
            (u < edge_tol) | (v < edge_tol) | (1.0 - u - v < edge_tol)
        )
        if np.any(grazing):
            continue

        hits = int(np.sum(near_tri))
        return (hits % 2) == 1

    return False


def _polygon_normal_area_planarity_interior(
    corners: np.ndarray,
) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """
    For a 3D polygon ``corners`` of shape ``(K, 3)``, return:
    ``(unit_normal, area, max_planarity_error, interior_point)``.

    Uses Newell/Stokes cross-product sum for exact normal/area even on
    non-convex polygons, and 2D ear-finding for a guaranteed strictly interior
    point on non-convex polygons.
    """
    k = corners.shape[0]
    rel = corners - corners[0]
    cross_sum = np.sum(np.cross(rel[:-1], rel[1:]), axis=0)
    norm_len = float(np.linalg.norm(cross_sum))
    if norm_len < 1e-12:
        return (
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            0.0,
            0.0,
            np.mean(corners, axis=0),
        )

    normal = cross_sum / norm_len
    area = 0.5 * norm_len
    proj = rel @ normal
    planarity_err = float(np.max(proj) - np.min(proj))

    if k == 3:
        return normal, area, planarity_err, np.mean(corners, axis=0)

    # Project onto orthonormal 2D basis (u_axis, v_axis) in the wall plane.
    edges = np.roll(corners, -1, axis=0) - corners
    edge_lens = np.linalg.norm(edges, axis=1)
    longest = int(np.argmax(edge_lens))
    u_axis = edges[longest] / edge_lens[longest]
    # Remove any tiny out-of-plane component and build v_axis = normal x u_axis.
    u_axis = u_axis - float(np.dot(u_axis, normal)) * normal
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm < 1e-12:
        return normal, area, planarity_err, np.mean(corners, axis=0)
    u_axis /= u_norm
    v_axis = np.cross(normal, u_axis)

    pts2 = np.column_stack([rel @ u_axis, rel @ v_axis])

    # Find a strictly convex ear triangle (i_prev, i, i_next) with no other vertex inside.
    for i in range(k):
        i_prev = (i - 1) % k
        i_next = (i + 1) % k
        a, b, c = pts2[i_prev], pts2[i], pts2[i_next]
        ab = b - a
        ac = c - a
        cross2 = ab[0] * ac[1] - ab[1] * ac[0]
        if cross2 <= 1e-12:
            continue

        # Check that no other polygon vertex lies inside or on triangle (a, b, c).
        has_inside = False
        for j in range(k):
            if j == i_prev or j == i or j == i_next:
                continue
            p = pts2[j]
            c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
            c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
            if c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12:
                has_inside = True
                break

        if not has_inside:
            interior = (corners[i_prev] + corners[i] + corners[i_next]) / 3.0
            return normal, area, planarity_err, interior

    return normal, area, planarity_err, np.mean(corners, axis=0)


def _find_duplicate_faces(canonical_faces: np.ndarray) -> Tuple[Tuple[int, int], ...]:
    """Find pairs of triangle face indices that share the exact same 3 vertices."""
    n_faces = canonical_faces.shape[0]
    if n_faces < 2:
        return ()
    sorted_f = np.sort(canonical_faces, axis=1)
    order = np.lexsort((sorted_f[:, 2], sorted_f[:, 1], sorted_f[:, 0]))
    sf = sorted_f[order]
    same_as_prev = np.all(sf[1:] == sf[:-1], axis=1)
    dup_pos = np.flatnonzero(same_as_prev)
    if dup_pos.size == 0:
        return ()
    dups = []
    for p in dup_pos.tolist():
        a, b = int(order[p]), int(order[p + 1])
        dups.append((min(a, b), max(a, b)))
    dups.sort()
    return tuple(dups)


def _check_normals_via_bvh(
    wall_corners: Sequence[np.ndarray],
    wall_normals: np.ndarray,
    wall_areas: np.ndarray,
    interior_points: np.ndarray,
    degenerate_set: set,
    cpp_geo: Optional[libroom.Geometry] = None,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """
    Use C++ BVH point-in-room parity to classify each wall's normal as outward,
    inward, or ambiguous (both sides same parity — open/baffle surface).
    """
    if cpp_geo is None:
        walls = []
        zero = np.zeros(1, dtype=np.float32)
        for i, c in enumerate(wall_corners):
            if i in degenerate_set:
                continue
            walls.append(libroom.Wall(c.T.astype(np.float32), zero, zero, f"w{i}"))
        if len(walls) < 4:
            return (), ()
        cpp_geo = libroom.Geometry(walls, False)

    inward: List[int] = []
    ambiguous: List[int] = []
    for i in range(len(wall_corners)):
        if i in degenerate_set:
            continue
        p = interior_points[i]
        n = wall_normals[i]
        base_delta = float(np.clip(1e-3 * np.sqrt(max(wall_areas[i], 0.0)), 2e-4, 1e-2))

        classified = False
        for scale in (1.0, 0.25):
            delta = base_delta * scale
            p_plus = (p + delta * n).astype(np.float32)
            p_minus = (p - delta * n).astype(np.float32)
            in_plus = bool(cpp_geo.contains(p_plus, False))
            in_minus = bool(cpp_geo.contains(p_minus, False))
            if in_plus != in_minus:
                if in_plus and not in_minus:
                    inward.append(i)
                classified = True
                break
        if not classified:
            ambiguous.append(i)

    return tuple(inward), tuple(ambiguous)


def _resolve_t_junction_boundary_edges(
    unique_verts: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    boundary_edge_indices: np.ndarray,
    tol: float,
) -> Tuple[int, int]:
    """
    Check whether unpaired polygon boundary edges are covered by collinear
    T-junction sub-edges from other walls.

    Returns ``(remaining_open_edges, n_resolved_t_junction_edges)``.
    """
    n_b = boundary_edge_indices.shape[0]
    if n_b == 0 or n_b > 2000:
        return n_b, 0

    b_u = edge_u[boundary_edge_indices]
    b_v = edge_v[boundary_edge_indices]
    # Collect unique endpoints appearing on boundary edges.
    ep_ids = np.unique(np.concatenate([b_u, b_v]))
    ep_pts = unique_verts[ep_ids]

    # Split each boundary segment at any boundary endpoint lying strictly on it.
    sub_u: List[int] = []
    sub_v: List[int] = []
    for k in range(n_b):
        u_id = int(b_u[k])
        v_id = int(b_v[k])
        a = unique_verts[u_id]
        b = unique_verts[v_id]
        ab = b - a
        ab_len_sq = float(np.dot(ab, ab))
        if ab_len_sq <= tol * tol:
            continue
        ab_len = float(np.sqrt(ab_len_sq))

        # Project all boundary endpoints onto line segment a -> b.
        ap = ep_pts - a[None, :]
        t = (ap @ ab) / ab_len_sq
        strictly_between = (t > tol / ab_len) & (t < 1.0 - tol / ab_len)
        cand = np.flatnonzero(strictly_between)

        splits: List[Tuple[float, int]] = []
        for ci in cand.tolist():
            pt = ep_pts[ci]
            proj = a + t[ci] * ab
            if float(np.linalg.norm(pt - proj)) <= tol:
                splits.append((float(t[ci]), int(ep_ids[ci])))

        if not splits:
            sub_u.append(u_id)
            sub_v.append(v_id)
        else:
            splits.sort(key=lambda x: x[0])
            chain = [u_id] + [vid for _, vid in splits] + [v_id]
            for j in range(len(chain) - 1):
                if chain[j] != chain[j + 1]:
                    sub_u.append(chain[j])
                    sub_v.append(chain[j + 1])

    if not sub_u:
        return 0, n_b

    # Count sub-edge multiplicities (pairs cancel out).
    counts: Dict[Tuple[int, int], int] = {}
    for u_id, v_id in zip(sub_u, sub_v):
        key = (u_id, v_id) if u_id < v_id else (v_id, u_id)
        counts[key] = counts.get(key, 0) + 1

    remaining = sum(1 for c in counts.values() if c == 1)
    resolved = n_b - remaining if remaining < n_b else 0
    return remaining, resolved


def _strictly_interior_point_in_shell(
    verts: np.ndarray,
    faces: np.ndarray,
    comp: np.ndarray,
    rel_flips: np.ndarray,
    vol_consistent: float,
) -> np.ndarray:
    """
    Compute a point strictly inside a closed triangle shell ``comp``.

    Steps slightly inward along the face normal of the largest triangle in
    ``comp``, clamping the step to half the closest self-intersection distance
    along that inward ray. This avoids placing the probe on a face coplanar
    with an enclosing shell (e.g., an obstacle resting directly on the floor).
    """
    comp_faces = faces[comp]
    v0 = verts[comp_faces[:, 0]]
    v1 = verts[comp_faces[:, 1]]
    v2 = verts[comp_faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    best = int(np.argmax(norms))
    n_len = float(norms[best])
    centroid = (v0[best] + v1[best] + v2[best]) / 3.0
    if n_len < 1e-12:
        return centroid

    # Outward unit normal of the chosen face under the component's positive-volume orientation.
    orient_sign = 1.0 if vol_consistent >= 0.0 else -1.0
    flip_sign = -1.0 if rel_flips[comp[best]] != 0 else 1.0
    d_in = -(orient_sign * flip_sign) * (cross[best] / n_len)

    # Find nearest forward intersection with comp_faces along d_in from centroid.
    e1 = v1 - v0
    e2 = v2 - v0
    tvec = centroid[None, :] - v0
    pvec = np.cross(d_in[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    non_parallel = np.abs(det) > 1e-12
    t_hit = None
    if np.any(non_parallel):
        inv_det = np.zeros_like(det)
        inv_det[non_parallel] = 1.0 / det[non_parallel]
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        qvec = np.cross(tvec, e1)
        v = np.einsum("ij,j->i", qvec, d_in) * inv_det
        t = np.einsum("ij,ij->i", e2, qvec) * inv_det
        hits = (
            non_parallel
            & (t > 1e-9)
            & (u >= -1e-7)
            & (v >= -1e-7)
            & (u + v <= 1.0 + 1e-7)
        )
        hits[best] = False
        if np.any(hits):
            t_hit = float(np.min(t[hits]))

    step = 0.5 * t_hit if t_hit is not None else 1e-3 * float(np.sqrt(0.5 * n_len))
    return centroid + step * d_in


def _analyze_mesh_orientation(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    tol: float = 1e-5,
):
    """
    Core $O(F)$ mesh topology & orientation analyzer shared by ``validate_mesh``
    and ``orient_mesh``.
    """
    n_faces = faces.shape[0]
    area_tol = max(tol * tol, 1e-12)

    # 1. Degenerate faces (repeated vertex indices or near-zero area).
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    # Exact vertex welding first; fall back to tolerance welding only if open edges exist.
    uniq_verts, inv = _weld_exact(verts)
    c_faces = inv[faces]
    dup_idx = (
        (c_faces[:, 0] == c_faces[:, 1])
        | (c_faces[:, 1] == c_faces[:, 2])
        | (c_faces[:, 0] == c_faces[:, 2])
    )
    degen_mask = (areas <= area_tol) | dup_idx
    degenerate_walls = tuple(int(i) for i in np.flatnonzero(degen_mask).tolist())

    # 2. Half-edge topology on canonical vertex IDs (excluding degenerate faces from edge graph).
    valid_face_ids = np.flatnonzero(~degen_mask).astype(np.int64)
    vf = c_faces[valid_face_ids]
    edge_u = np.concatenate([vf[:, 0], vf[:, 1], vf[:, 2]])
    edge_v = np.concatenate([vf[:, 1], vf[:, 2], vf[:, 0]])
    edge_f = np.concatenate([valid_face_ids, valid_face_ids, valid_face_ids])

    (
        n_boundary,
        n_non_manifold,
        n_inconsistent,
        adj_f0,
        adj_f1,
        adj_same_dir,
        _,
    ) = _analyze_edges_vectorized(edge_u, edge_v, edge_f, uniq_verts.shape[0])

    # If exact welding left boundary edges, retry with tolerance welding to handle
    # near-duplicate coordinates from float32 / CAD exports.
    if n_boundary > 0 and tol > 0.0:
        tol_verts, tol_inv = _weld_tolerance(uniq_verts, inv, tol)
        if tol_verts.shape[0] < uniq_verts.shape[0]:
            uniq_verts = tol_verts
            inv = tol_inv
            c_faces = inv[faces]
            dup_idx = (
                (c_faces[:, 0] == c_faces[:, 1])
                | (c_faces[:, 1] == c_faces[:, 2])
                | (c_faces[:, 0] == c_faces[:, 2])
            )
            degen_mask = (areas <= area_tol) | dup_idx
            degenerate_walls = tuple(
                int(i) for i in np.flatnonzero(degen_mask).tolist()
            )
            valid_face_ids = np.flatnonzero(~degen_mask).astype(np.int64)
            vf = c_faces[valid_face_ids]
            edge_u = np.concatenate([vf[:, 0], vf[:, 1], vf[:, 2]])
            edge_v = np.concatenate([vf[:, 1], vf[:, 2], vf[:, 0]])
            edge_f = np.concatenate([valid_face_ids, valid_face_ids, valid_face_ids])
            (
                n_boundary,
                n_non_manifold,
                n_inconsistent,
                adj_f0,
                adj_f1,
                adj_same_dir,
                _,
            ) = _analyze_edges_vectorized(edge_u, edge_v, edge_f, uniq_verts.shape[0])

    # 3. Duplicate faces.
    duplicate_walls = _find_duplicate_faces(c_faces)

    # 4. Connected components and BFS consistent winding.
    components, rel_flips, non_orientable = _bfs_orient_components(
        n_faces, adj_f0, adj_f1, adj_same_dir
    )

    # 5. Compute raw volume and per-component desired flip mask.
    raw_volume = _mesh_signed_volume(verts, faces)
    desired_flips = np.zeros(n_faces, dtype=np.int8)
    can_use_signed_vol = (
        n_boundary == 0
        and n_non_manifold == 0
        and len(non_orientable) == 0
        and len(degenerate_walls) == 0
        and len(duplicate_walls) == 0
    )

    if can_use_signed_vol:
        comp_vols = [
            _mesh_signed_volume(verts, faces, comp, rel_flips) for comp in components
        ]
        # Compute nesting depth for multi-component meshes (outer shell = depth 0 -> V > 0;
        # inner obstacle cavity = depth 1 -> V < 0 so normals point away from air).
        depths = [0] * len(components)
        if len(components) > 1:
            comp_shells = [faces[c] for c in components]
            comp_reps = [
                _strictly_interior_point_in_shell(
                    verts, faces, comp, rel_flips, comp_vols[ci]
                )
                for ci, comp in enumerate(components)
            ]
            for i in range(len(components)):
                depth = 0
                for j in range(len(components)):
                    if i == j:
                        continue
                    if _point_in_triangle_shell(comp_reps[i], verts, comp_shells[j]):
                        depth += 1
                depths[i] = depth

        for ci, comp in enumerate(components):
            vol_consistent = comp_vols[ci]
            # Even depth: outer boundary (normals outward -> V > 0).
            # Odd depth: inner obstacle cavity (normals into obstacle -> V < 0).
            want_positive = (depths[ci] % 2) == 0
            if (want_positive and vol_consistent < 0.0) or (
                (not want_positive) and vol_consistent > 0.0
            ):
                desired_flips[comp] = 1 - rel_flips[comp]
            else:
                desired_flips[comp] = rel_flips[comp]
    else:
        # Still provide consistent relative flips per component for orient_mesh fallback.
        for ci, comp in enumerate(components):
            if ci in non_orientable:
                continue
            vol_consistent = _mesh_signed_volume(verts, faces, comp, rel_flips)
            if vol_consistent < 0.0:
                desired_flips[comp] = 1 - rel_flips[comp]
            else:
                desired_flips[comp] = rel_flips[comp]

    return {
        "n_faces": n_faces,
        "areas": areas,
        "degenerate_walls": degenerate_walls,
        "duplicate_walls": duplicate_walls,
        "n_boundary": n_boundary,
        "n_non_manifold": n_non_manifold,
        "n_inconsistent": n_inconsistent,
        "components": components,
        "non_orientable": non_orientable,
        "raw_volume": raw_volume,
        "desired_flips": desired_flips,
        "can_use_signed_vol": can_use_signed_vol,
    }


def validate_mesh(
    vertices,
    faces,
    *,
    check_watertight: bool = True,
    check_normals: bool = True,
    tol: float = 1e-5,
) -> GeometryValidationReport:
    """
    Validate a 3D triangular mesh against acoustic simulator assumptions.

    Uses $O(F)$ vectorized half-edge analysis + signed volume on closed manifold
    meshes, with a BVH ray-parity fallback when faces have non-manifold edges or
    inconsistent topology.

    Parameters
    ----------
    vertices : array_like, shape (n_vertices, 3)
        3D vertex coordinates.
    faces : array_like, shape (n_faces, 3)
        Integer triangle vertex indices.
    check_watertight : bool, optional
        If ``True`` (default), require zero open boundary edges and manifold edges.
    check_normals : bool, optional
        If ``True`` (default), require all faces to be oriented with outward
        normals and strictly positive enclosed volume.
    tol : float, optional
        Geometric tolerance in meters (default: ``1e-5``).

    Returns
    -------
    GeometryValidationReport
    """
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ValueError(
            "`vertices` must have shape (n_vertices, 3) with n_vertices >= 3 "
            f"(got {verts.shape})."
        )
    if not np.all(np.isfinite(verts)):
        raise ValueError("`vertices` must contain only finite values.")

    faces_arr = np.asarray(faces)
    if not np.issubdtype(faces_arr.dtype, np.integer):
        raise ValueError("`faces` must contain integer vertex indices.")
    if faces_arr.ndim != 2 or faces_arr.shape[1] != 3 or faces_arr.shape[0] < 4:
        raise ValueError(
            "`faces` must have shape (n_faces, 3) with n_faces >= 4 "
            f"(got {faces_arr.shape})."
        )
    if faces_arr.min() < 0 or faces_arr.max() >= verts.shape[0]:
        raise ValueError("`faces` contains out-of-range vertex indices.")
    faces_arr = np.ascontiguousarray(faces_arr, dtype=np.int64)

    info = _analyze_mesh_orientation(verts, faces_arr, tol=tol)
    n_faces = info["n_faces"]
    degenerate_walls = info["degenerate_walls"]
    duplicate_walls = info["duplicate_walls"]
    n_boundary = info["n_boundary"]
    n_non_manifold = info["n_non_manifold"]
    n_inconsistent = info["n_inconsistent"]
    components = info["components"]
    non_orientable = info["non_orientable"]
    volume = info["raw_volume"]
    desired_flips = info["desired_flips"]
    can_use_signed_vol = info["can_use_signed_vol"]

    is_watertight = n_boundary == 0
    is_manifold = n_non_manifold == 0

    errors: List[str] = []
    warnings_list: List[str] = []

    if degenerate_walls:
        sample = degenerate_walls[:10]
        suffix = "..." if len(degenerate_walls) > 10 else ""
        errors.append(
            f"Found {len(degenerate_walls)} degenerate (zero-area or repeated-vertex) "
            f"face(s): {sample}{suffix}."
        )
    if duplicate_walls:
        sample = duplicate_walls[:5]
        suffix = "..." if len(duplicate_walls) > 5 else ""
        errors.append(
            f"Found {len(duplicate_walls)} duplicate face pair(s): {sample}{suffix}."
        )
    if check_watertight and not is_watertight:
        errors.append(
            f"Mesh is not watertight: found {n_boundary} open boundary edge(s) "
            "(holes or cracks)."
        )
    if check_watertight and not is_manifold:
        errors.append(
            f"Mesh is non-manifold: found {n_non_manifold} edge(s) shared by "
            "more than 2 faces."
        )
    if non_orientable:
        errors.append(
            f"Mesh has {len(non_orientable)} non-orientable component(s) "
            "(cannot assign consistent outward normals)."
        )

    inward_walls: Tuple[int, ...] = ()
    if check_normals:
        if can_use_signed_vol:
            inward_walls = tuple(
                int(i) for i in np.flatnonzero(desired_flips != 0).tolist()
            )
        elif not degenerate_walls and is_watertight:
            # Fallback to BVH ray-parity for non-manifold closed meshes.
            tri_corners = [verts[faces_arr[i]] for i in range(n_faces)]
            v0 = verts[faces_arr[:, 0]]
            v1 = verts[faces_arr[:, 1]]
            v2 = verts[faces_arr[:, 2]]
            raw_n = np.cross(v1 - v0, v2 - v0)
            n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
            unit_n = np.divide(raw_n, np.maximum(n_len, 1e-12))
            centroids = (v0 + v1 + v2) / 3.0
            inward_walls, _ = _check_normals_via_bvh(
                tri_corners, unit_n, info["areas"], centroids, set(degenerate_walls)
            )
        elif n_inconsistent > 0:
            inward_walls = tuple(
                int(i) for i in np.flatnonzero(desired_flips != 0).tolist()
            )

        if n_inconsistent > 0:
            errors.append(
                f"Inconsistent face winding across {n_inconsistent} shared edge(s); "
                "pass auto_orient=True to orient faces consistently."
            )
        if inward_walls:
            if len(inward_walls) == n_faces:
                errors.append(
                    f"All {n_faces} faces have inward-pointing normals "
                    f"(volume = {volume:.4g} m^3). Reverse face winding or pass "
                    "auto_orient=True."
                )
            else:
                sample = inward_walls[:10]
                suffix = "..." if len(inward_walls) > 10 else ""
                errors.append(
                    f"Found {len(inward_walls)} face(s) with inward-pointing normals: "
                    f"{sample}{suffix}. Pass auto_orient=True to fix automatically."
                )
        if is_watertight and is_manifold and volume <= 0.0 and not inward_walls:
            errors.append(
                f"Enclosed mesh volume must be positive (got {volume:.4g} m^3)."
            )

    if len(components) > 1:
        warnings_list.append(
            f"Mesh consists of {len(components)} disconnected surface components."
        )

    is_oriented_outward = (
        len(inward_walls) == 0
        and n_inconsistent == 0
        and len(non_orientable) == 0
        and (volume > 0.0 if is_watertight else True)
    )
    is_valid = len(errors) == 0

    return GeometryValidationReport(
        is_valid=is_valid,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        is_oriented_outward=is_oriented_outward,
        volume=volume,
        n_walls=n_faces,
        n_components=len(components),
        n_boundary_edges=n_boundary,
        n_non_manifold_edges=n_non_manifold,
        degenerate_walls=degenerate_walls,
        non_planar_walls=(),
        duplicate_walls=duplicate_walls,
        inward_walls=inward_walls,
        inconsistent_edges=n_inconsistent,
        errors=tuple(errors),
        warnings=tuple(warnings_list),
    )


def orient_mesh(
    vertices,
    faces,
    *,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return a copy of ``faces`` with triangles consistently wound so normals
    point outward from the enclosed acoustic air volume.

    Uses $O(F)$ half-edge BFS + signed volume per closed manifold component
    (accounting for nested inner obstacle cavities), falling back to BVH
    ray-parity orientation when the mesh has non-manifold edges.

    Parameters
    ----------
    vertices : array_like, shape (n_vertices, 3)
        3D vertex coordinates.
    faces : array_like, shape (n_faces, 3)
        Integer triangle vertex indices.
    tol : float, optional
        Vertex-welding tolerance in meters (default: ``1e-5``).

    Returns
    -------
    oriented_faces : ndarray, shape (n_faces, 3), dtype int32
        Re-oriented face index array.
    flipped : ndarray of bool, shape (n_faces,)
        Boolean mask indicating which faces had their winding reversed.
    """
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ValueError(
            "`vertices` must have shape (n_vertices, 3) with n_vertices >= 3 "
            f"(got {verts.shape})."
        )
    if not np.all(np.isfinite(verts)):
        raise ValueError("`vertices` must contain only finite values.")

    faces_raw = np.asarray(faces)
    if not np.issubdtype(faces_raw.dtype, np.integer):
        raise ValueError("`faces` must contain integer vertex indices.")
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or faces_raw.shape[0] < 4:
        raise ValueError(
            "`faces` must have shape (n_faces, 3) with n_faces >= 4 "
            f"(got {faces_raw.shape})."
        )
    if faces_raw.min() < 0 or faces_raw.max() >= verts.shape[0]:
        raise ValueError("`faces` contains out-of-range vertex indices.")
    faces_in = np.ascontiguousarray(faces_raw, dtype=np.int64)

    info = _analyze_mesh_orientation(verts, faces_in, tol=tol)
    n_faces = info["n_faces"]

    if info["non_orientable"]:
        raise ValueError(
            "Cannot auto-orient a non-orientable mesh (contains an odd "
            "orientation-reversing cycle)."
        )

    if info["can_use_signed_vol"]:
        flipped = info["desired_flips"] != 0
    elif info["n_boundary"] == 0 and not info["degenerate_walls"]:
        # Fallback to BVH ray-parity for closed non-manifold meshes.
        tri_corners = [verts[faces_in[i]] for i in range(n_faces)]
        v0 = verts[faces_in[:, 0]]
        v1 = verts[faces_in[:, 1]]
        v2 = verts[faces_in[:, 2]]
        raw_n = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
        unit_n = np.divide(raw_n, np.maximum(n_len, 1e-12))
        centroids = (v0 + v1 + v2) / 3.0
        inward, _ = _check_normals_via_bvh(
            tri_corners, unit_n, info["areas"], centroids, set()
        )
        flipped = np.zeros(n_faces, dtype=bool)
        if inward:
            flipped[list(inward)] = True
    else:
        # Best-effort BFS + signed-volume orientation even on open meshes.
        flipped = info["desired_flips"] != 0

    oriented = faces_in.astype(np.int32, copy=True)
    if np.any(flipped):
        oriented[flipped] = oriented[flipped][:, ::-1]
    return oriented, flipped


def validate_walls(
    wall_corners: Sequence[np.ndarray],
    *,
    check_watertight: bool = True,
    check_normals: bool = True,
    tol: float = 1e-5,
    cpp_geo: Optional[libroom.Geometry] = None,
) -> GeometryValidationReport:
    """
    Validate a collection of 3D planar polygon walls against acoustic simulator
    assumptions (non-degenerate, planar, watertight, positive volume, outward normals).

    Parameters
    ----------
    wall_corners : sequence of ndarray, each shape (K_i, 3)
        Row-major 3D polygon vertex arrays.
    check_watertight : bool, optional
        If ``True`` (default), check that wall edges form a closed boundary
        (supporting collinear T-junctions on polygonal rooms).
    check_normals : bool, optional
        If ``True`` (default), verify outward-pointing normals via half-edge
        topology + signed volume or BVH ray-parity fallback.
    tol : float, optional
        Geometric tolerance in meters (default: ``1e-5``).
    cpp_geo : libroom.Geometry, optional
        Pre-compiled C++ geometry with BVH for fast normal parity queries.

    Returns
    -------
    GeometryValidationReport
    """
    n_walls = len(wall_corners)
    if n_walls < 4:
        raise ValueError(f"A 3D room requires at least 4 walls (got {n_walls}).")

    area_tol = max(tol * tol, 1e-12)
    normals = np.zeros((n_walls, 3), dtype=np.float64)
    areas = np.zeros(n_walls, dtype=np.float64)
    interiors = np.zeros((n_walls, 3), dtype=np.float64)
    degenerate: List[int] = []
    non_planar: List[int] = []

    all_pts_list = []
    offsets = [0]
    for i, c in enumerate(wall_corners):
        arr = np.asarray(c, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 3:
            raise ValueError(
                f"Wall {i} corners must have shape (K, 3) with K >= 3 (got {arr.shape})."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Wall {i} corners must contain only finite values.")
        n, a, plan_err, interior = _polygon_normal_area_planarity_interior(arr)
        normals[i] = n
        areas[i] = a
        interiors[i] = interior
        if a <= area_tol:
            degenerate.append(i)
        elif plan_err > max(tol, 1e-12):
            non_planar.append(i)
        all_pts_list.append(arr)
        offsets.append(offsets[-1] + arr.shape[0])

    # Translation-invariant volume via divergence theorem.
    v_ref = all_pts_list[0][0]
    volume = (
        sum(
            float(np.dot(all_pts_list[i][0] - v_ref, normals[i])) * float(areas[i])
            for i in range(n_walls)
        )
        / 3.0
    )

    # Weld vertices across polygon walls to analyze edge topology.
    all_pts = np.concatenate(all_pts_list, axis=0)
    uniq_verts, inv = _weld_exact(all_pts)

    def _build_poly_edges(inv_map: np.ndarray, n_v: int):
        degen_set = set(degenerate)
        eu_list = []
        ev_list = []
        ef_list = []
        sig_to_walls: Dict[Tuple[int, ...], List[int]] = {}
        for i in range(n_walls):
            vids = inv_map[offsets[i] : offsets[i + 1]]
            sig = tuple(sorted(set(vids.tolist())))
            sig_to_walls.setdefault(sig, []).append(i)
            if i in degen_set:
                continue
            k = vids.shape[0]
            for j in range(k):
                u_id = int(vids[j])
                v_id = int(vids[(j + 1) % k])
                if u_id != v_id:
                    eu_list.append(u_id)
                    ev_list.append(v_id)
                    ef_list.append(i)
        eu = np.array(eu_list, dtype=np.int64)
        ev = np.array(ev_list, dtype=np.int64)
        ef = np.array(ef_list, dtype=np.int64)
        dups = []
        for ws in sig_to_walls.values():
            if len(ws) > 1:
                for a_idx in range(len(ws) - 1):
                    dups.append((ws[a_idx], ws[a_idx + 1]))
        dups.sort()
        res = _analyze_edges_vectorized(eu, ev, ef, n_v)
        return eu, ev, ef, tuple(dups), res

    eu, ev, ef, duplicate_walls, edge_res = _build_poly_edges(inv, uniq_verts.shape[0])
    (
        n_boundary,
        n_non_manifold,
        n_inconsistent,
        adj_f0,
        adj_f1,
        adj_same_dir,
        boundary_indices,
    ) = edge_res

    if n_boundary > 0 and tol > 0.0:
        tol_verts, tol_inv = _weld_tolerance(uniq_verts, inv, tol)
        if tol_verts.shape[0] < uniq_verts.shape[0]:
            uniq_verts = tol_verts
            inv = tol_inv
            eu, ev, ef, duplicate_walls, edge_res = _build_poly_edges(
                inv, uniq_verts.shape[0]
            )
            (
                n_boundary,
                n_non_manifold,
                n_inconsistent,
                adj_f0,
                adj_f1,
                adj_same_dir,
                boundary_indices,
            ) = edge_res

    warnings_list: List[str] = []
    has_t_junctions = False
    if n_boundary > 0:
        rem, resolved = _resolve_t_junction_boundary_edges(
            uniq_verts, eu, ev, boundary_indices, max(tol, 1e-12)
        )
        if resolved > 0:
            has_t_junctions = True
            n_boundary = rem
            warnings_list.append(
                f"Detected {resolved} T-junction edge(s) covered by adjacent walls."
            )

    components, rel_flips, non_orientable = _bfs_orient_components(
        n_walls, adj_f0, adj_f1, adj_same_dir
    )

    is_watertight = n_boundary == 0
    is_manifold = n_non_manifold == 0

    errors: List[str] = []
    if degenerate:
        errors.append(
            f"Found {len(degenerate)} degenerate (zero-area) wall(s): {tuple(degenerate[:10])}."
        )
    if non_planar:
        errors.append(
            f"Found {len(non_planar)} non-planar wall(s): {tuple(non_planar[:10])}."
        )
    if duplicate_walls:
        errors.append(
            f"Found {len(duplicate_walls)} duplicate wall pair(s): {duplicate_walls[:5]}."
        )
    if check_watertight and not is_watertight:
        errors.append(
            f"Room geometry is not watertight: found {n_boundary} open boundary edge(s)."
        )
    if check_watertight and not is_manifold:
        errors.append(
            f"Room geometry is non-manifold: found {n_non_manifold} edge(s) shared by "
            "more than 2 walls."
        )
    if non_orientable:
        errors.append(
            f"Room geometry has {len(non_orientable)} non-orientable component(s)."
        )

    inward_walls: Tuple[int, ...] = ()
    ambiguous_walls: Tuple[int, ...] = ()
    if check_normals and not degenerate and not non_planar:
        # Fast O(F) path when single clean watertight manifold component with no T-junctions.
        if (
            is_watertight
            and is_manifold
            and not has_t_junctions
            and len(components) == 1
            and not non_orientable
            and not duplicate_walls
        ):
            comp = components[0]
            # Evaluate volume with consistent relative flips.
            vol_consistent = (
                sum(
                    (-1.0 if rel_flips[i] else 1.0)
                    * float(np.dot(all_pts_list[i][0] - v_ref, normals[i]))
                    * float(areas[i])
                    for i in comp
                )
                / 3.0
            )
            desired = (1 - rel_flips) if vol_consistent < 0.0 else rel_flips
            inward_walls = tuple(int(i) for i in np.flatnonzero(desired != 0).tolist())
        elif is_watertight:
            # General BVH ray-parity check (handles T-junctions & multi-component walls).
            inward_walls, ambiguous_walls = _check_normals_via_bvh(
                all_pts_list,
                normals,
                areas,
                interiors,
                set(degenerate),
                cpp_geo=cpp_geo,
            )

        if n_inconsistent > 0:
            errors.append(
                f"Inconsistent wall winding across {n_inconsistent} shared edge(s)."
            )
        if inward_walls:
            if len(inward_walls) == n_walls:
                errors.append(
                    f"All {n_walls} walls have inward-pointing normals "
                    f"(volume = {volume:.4g} m^3)."
                )
            else:
                errors.append(
                    f"Found {len(inward_walls)} wall(s) with inward-pointing normals: "
                    f"{inward_walls[:10]}."
                )
        if ambiguous_walls:
            warnings_list.append(
                f"Normal parity was ambiguous on {len(ambiguous_walls)} wall(s): "
                f"{ambiguous_walls[:10]}."
            )
        if is_watertight and is_manifold and volume <= 0.0 and not inward_walls:
            errors.append(
                f"Enclosed room volume must be positive (got {volume:.4g} m^3)."
            )

    if len(components) > 1 and not has_t_junctions:
        warnings_list.append(
            f"Room geometry consists of {len(components)} disconnected components."
        )

    is_oriented_outward = (
        len(inward_walls) == 0
        and n_inconsistent == 0
        and len(non_orientable) == 0
        and (volume > 0.0 if is_watertight else True)
    )
    is_valid = len(errors) == 0

    return GeometryValidationReport(
        is_valid=is_valid,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        is_oriented_outward=is_oriented_outward,
        volume=volume,
        n_walls=n_walls,
        n_components=len(components),
        n_boundary_edges=n_boundary,
        n_non_manifold_edges=n_non_manifold,
        degenerate_walls=tuple(degenerate),
        non_planar_walls=tuple(non_planar),
        duplicate_walls=duplicate_walls,
        inward_walls=inward_walls,
        inconsistent_edges=n_inconsistent,
        errors=tuple(errors),
        warnings=tuple(warnings_list),
    )


def orient_walls(
    wall_corners: Sequence[np.ndarray],
    *,
    tol: float = 1e-5,
    cpp_geo: Optional[libroom.Geometry] = None,
) -> Tuple[Tuple[np.ndarray, ...], np.ndarray]:
    """
    Return polygon wall corner arrays with vertex order reversed on any wall
    whose normal points inward.

    Parameters
    ----------
    wall_corners : sequence of ndarray, each shape (K_i, 3)
        Row-major 3D polygon vertex arrays.
    tol : float, optional
        Geometric tolerance in meters (default: ``1e-5``).
    cpp_geo : libroom.Geometry, optional
        Pre-compiled C++ geometry with BVH.

    Returns
    -------
    oriented_walls : tuple of ndarray
        Copy of ``wall_corners`` with inward walls reversed.
    flipped : ndarray of bool, shape (n_walls,)
        Boolean mask indicating which walls were flipped.
    """
    report = validate_walls(
        wall_corners,
        check_watertight=False,
        check_normals=True,
        tol=tol,
        cpp_geo=cpp_geo,
    )
    n_walls = len(wall_corners)
    flipped = np.zeros(n_walls, dtype=bool)
    if report.inward_walls:
        flipped[list(report.inward_walls)] = True

    oriented = tuple(
        (
            np.asarray(c, dtype=np.float64)[::-1].copy()
            if flipped[i]
            else np.asarray(c, dtype=np.float64).copy()
        )
        for i, c in enumerate(wall_corners)
    )
    return oriented, flipped
