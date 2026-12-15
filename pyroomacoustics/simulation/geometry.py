# Pure, immutable 3D room geometry and wall materials (decoupled from simulation state)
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
"""Immutable 3D room geometry classes: RoomGeometry, ShoeBoxGeometry, AnechoicGeometry."""

import threading
from types import MappingProxyType
from typing import Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.spatial as spatial
from scipy.optimize import brentq

from .. import libroom
from ..acoustics import AntoniOctaveFilterBank, rt60_eyring, rt60_sabine
from ..parameters import Material, eps
from .config import RIRConfig
from .medium import Medium
from .validation import (
    GeometryValidationReport,
    _orient_and_validate_mesh,
    _orient_walls,
    _validate_mesh_inputs,
    _validate_tol,
    _validate_walls,
    orient_mesh,
    validate_mesh,
)

SHOEBOX_WALL_NAMES = ("west", "east", "south", "north", "floor", "ceiling")


def _clone_material(mat: Material) -> Material:
    """Return a deep-enough copy of ``Material`` so resampling never mutates caller data."""
    abs_dict = {
        k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v)
        for k, v in mat.energy_absorption.items()
    }
    scat_dict = {
        k: (list(v) if isinstance(v, (list, tuple, np.ndarray)) else v)
        for k, v in mat.scattering.items()
    }
    return Material(energy_absorption=abs_dict, scattering=scat_dict)


def _polygon_normal_and_area_3d(corners: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute unit outward normal and area of a planar 3D polygon with vertices
    ordered counter-clockwise when viewed from outside.

    Uses the translation-invariant Newell/Stokes cross-product sum so normals
    and areas are exact even for non-convex polygons starting at a reflex vertex.

    Parameters
    ----------
    corners : ndarray, shape (K, 3)
    """
    rel = corners - corners[0]
    cross_sum = np.sum(np.cross(rel[:-1], rel[1:]), axis=0)
    norm_len = float(np.linalg.norm(cross_sum))
    if norm_len < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    return cross_sum / norm_len, 0.5 * norm_len


def _is_convex_3d(wall_corners: Sequence[np.ndarray]) -> bool:
    """Return True if every wall centroid lies on the 3D convex hull."""
    all_pts = np.concatenate(wall_corners, axis=0)
    try:
        convex_hull = spatial.ConvexHull(all_pts)
    except spatial.QhullError:
        return False
    normals = convex_hull.equations[:, :-1]
    offsets = convex_hull.equations[:, -1]

    centers = np.array([np.mean(c, axis=0, dtype=np.float64) for c in wall_corners])
    n_walls = centers.shape[0]

    chunk_size = 2048
    for start in range(0, n_walls, chunk_size):
        end = min(start + chunk_size, n_walls)
        distances = np.abs(centers[start:end] @ normals.T + offsets)
        if not np.all(np.any(distances < eps, axis=1)):
            return False
    return True


def _shoebox_wall_corners(dims: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Build the 6 wall corner arrays (each shape (4, 3)) in canonical ShoeBox order."""
    lx, ly, lz = float(dims[0]), float(dims[1]), float(dims[2])
    west = np.array(
        [[0.0, ly, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, lz], [0.0, ly, lz]],
        dtype=np.float64,
    )
    east = np.array(
        [[lx, 0.0, 0.0], [lx, ly, 0.0], [lx, ly, lz], [lx, 0.0, lz]],
        dtype=np.float64,
    )
    south = np.array(
        [[0.0, 0.0, 0.0], [lx, 0.0, 0.0], [lx, 0.0, lz], [0.0, 0.0, lz]],
        dtype=np.float64,
    )
    north = np.array(
        [[lx, ly, 0.0], [0.0, ly, 0.0], [0.0, ly, lz], [lx, ly, lz]],
        dtype=np.float64,
    )
    floor = np.array(
        [[lx, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, ly, 0.0], [lx, ly, 0.0]],
        dtype=np.float64,
    )
    ceiling = np.array(
        [[lx, 0.0, lz], [lx, ly, lz], [0.0, ly, lz], [0.0, 0.0, lz]],
        dtype=np.float64,
    )
    return (west, east, south, north, floor, ceiling)


class RoomGeometry:
    """
    Immutable 3D room geometry and surface acoustic materials.

    ``RoomGeometry`` holds pure geometric vertices (row-major ``(K, 3)`` per
    wall) and unresampled :py:class:`~pyroomacoustics.parameters.Material`
    definitions. It is independent of sampling rate, air physics, transducers,
    and global ``pyroomacoustics.constants``.

    Use :py:meth:`from_mesh`, :py:meth:`from_floorplan`,
    :py:class:`ShoeBoxGeometry`, or :py:class:`AnechoicGeometry` to construct
    instances.

    Parameters
    ----------
    wall_corners : sequence of array_like, each shape (K_i, 3)
        Row-major 3D polygon corner arrays for each wall (at least 4 walls).
    materials : Material or sequence of Material, optional
        Single material applied to all walls, or one material per wall.
    wall_names : sequence of str, optional
        Optional per-wall names.
    validate : bool, optional
        If ``True`` (default), validate that the room is watertight, manifold,
        planar, non-degenerate, and oriented with outward-pointing normals.
    tol : float, optional
        Non-negative geometric tolerance in meters used by validation
        (default: ``1e-5``).
    """

    dim: int = 3
    is_anechoic: bool = False
    is_shoebox: bool = False

    def __init__(
        self,
        wall_corners: Sequence[np.ndarray],
        materials: Optional[Union[Material, Sequence[Material]]] = None,
        wall_names: Optional[Sequence[str]] = None,
        *,
        mesh_vertices: Optional[np.ndarray] = None,
        mesh_faces: Optional[np.ndarray] = None,
        validate: bool = True,
        tol: float = 1e-5,
    ):
        n_walls = len(wall_corners)
        if n_walls < 4:
            raise ValueError(
                f"A 3D RoomGeometry requires at least 4 walls (got {n_walls})."
            )

        cleaned_corners = []
        for idx, c in enumerate(wall_corners):
            arr = np.asarray(c, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 3:
                raise ValueError(
                    f"Wall {idx} corners must have row-major shape (K, 3) "
                    f"with K >= 3 (got {arr.shape})."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Wall {idx} corners must contain only finite values.")
            arr = arr.copy()
            arr.setflags(write=False)
            cleaned_corners.append(arr)

        self._wall_corners: Tuple[np.ndarray, ...] = tuple(cleaned_corners)

        # Deduplicate cloned materials by original object identity so shared
        # materials are only resampled once in compile() / rt60_theory().
        if materials is None:
            default_mat = _clone_material(Material(0.0, 0.0))
            mats = tuple(default_mat for _ in range(n_walls))
        elif isinstance(materials, Material):
            shared_mat = _clone_material(materials)
            mats = tuple(shared_mat for _ in range(n_walls))
        else:
            mat_list = list(materials)
            if len(mat_list) != n_walls:
                raise ValueError(
                    f"Expected {n_walls} materials (one per wall), got {len(mat_list)}."
                )
            cloned_by_id = {}
            deduped = []
            for mat in mat_list:
                if not isinstance(mat, Material):
                    raise TypeError(
                        f"Expected Material instances (got {type(mat).__name__})."
                    )
                mid = id(mat)
                if mid not in cloned_by_id:
                    cloned_by_id[mid] = _clone_material(mat)
                deduped.append(cloned_by_id[mid])
            mats = tuple(deduped)
        self._materials: Tuple[Material, ...] = mats

        if wall_names is None:
            names = tuple(f"wall_{i}" for i in range(n_walls))
        else:
            names = tuple(str(n) for n in wall_names)
            if len(names) != n_walls:
                raise ValueError(f"Expected {n_walls} wall names, got {len(names)}.")
        self._wall_names: Tuple[str, ...] = names
        self._wall_name_to_idx: Mapping[str, int] = MappingProxyType(
            {name: i for i, name in enumerate(names)}
        )

        if (mesh_vertices is None) != (mesh_faces is None):
            raise ValueError(
                "`mesh_vertices` and `mesh_faces` must both be provided or both be None."
            )
        if mesh_vertices is not None and mesh_faces is not None:
            mv_f64, mf_i64 = _validate_mesh_inputs(mesh_vertices, mesh_faces)
            if mf_i64.shape[0] != n_walls:
                raise ValueError(
                    f"`mesh_faces` row count ({mf_i64.shape[0]}) must match "
                    f"number of walls ({n_walls})."
                )
            mv = mv_f64.copy()
            mv.setflags(write=False)
            mf = mf_i64.astype(np.int32, copy=True)
            mf.setflags(write=False)
            self._mesh_vertices: Optional[np.ndarray] = mv
            self._mesh_faces: Optional[np.ndarray] = mf
        else:
            self._mesh_vertices = None
            self._mesh_faces = None

        # Precompute wall areas, normals, volume, and bounding box.
        areas = np.empty(n_walls, dtype=np.float64)
        v_ref = self._wall_corners[0][0]
        vol_acc = 0.0
        for i, corners in enumerate(self._wall_corners):
            normal, area = _polygon_normal_and_area_3d(corners)
            areas[i] = area
            vol_acc += float(np.dot(normal, corners[0] - v_ref)) * area
        areas.setflags(write=False)
        self._wall_areas: np.ndarray = areas
        self._volume: float = vol_acc / 3.0

        all_pts = np.concatenate(self._wall_corners, axis=0)
        bbox = np.vstack([np.min(all_pts, axis=0), np.max(all_pts, axis=0)])
        bbox.setflags(write=False)
        self._bbox: np.ndarray = bbox

        # Lazy thread-safe cache for spatial containment queries (is_inside) and convexity.
        self._query_lock = threading.Lock()
        self._query_cpp_geo: Optional[libroom.Geometry] = None
        self._is_convex: Optional[bool] = None

        if validate:
            self.validate(tol=tol).raise_if_invalid()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_query_lock", None)
        state.pop("_query_cpp_geo", None)
        state.pop("_wall_name_to_idx", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._query_lock = threading.Lock()
        self._query_cpp_geo = None
        self._wall_name_to_idx = MappingProxyType(
            {name: i for i, name in enumerate(self._wall_names)}
        )
        for arr in self._wall_corners:
            arr.setflags(write=False)
        for attr in ("_wall_areas", "_bbox", "_mesh_vertices", "_mesh_faces", "_dims"):
            val = getattr(self, attr, None)
            if isinstance(val, np.ndarray):
                val.setflags(write=False)

    @classmethod
    def from_mesh(
        cls,
        vertices,
        faces,
        materials: Optional[Union[Material, Sequence[Material]]] = None,
        wall_names: Optional[Sequence[str]] = None,
        *,
        validate: bool = True,
        auto_orient: bool = False,
        tol: float = 1e-5,
    ) -> "RoomGeometry":
        """
        Construct a 3D ``RoomGeometry`` from a triangular surface mesh.

        Parameters
        ----------
        vertices : array_like, shape (n_vertices, 3)
            3D vertex coordinates.
        faces : array_like, shape (n_faces, 3)
            Integer indices into ``vertices``. Triangles should be wound
            counter-clockwise when viewed from outside so normals point outward.
        materials : Material or sequence of Material, optional
            Single material for all faces or one material per face.
        wall_names : sequence of str, optional
            Optional per-face names.
        validate : bool, optional
            If ``True`` (default), validate that the mesh is watertight,
            manifold, non-degenerate, and has outward-pointing normals with
            positive enclosed volume. Pass ``False`` to skip validation (e.g.,
            to inspect issues with :py:meth:`validate`).
        auto_orient : bool, optional
            If ``True``, automatically orient triangle winding so face normals
            point outward from the acoustic air volume before validation.
            Default: ``False``.
        tol : float, optional
            Geometric tolerance in meters used by validation and orientation
            (default: ``1e-5``).
        """
        verts, faces_i64 = _validate_mesh_inputs(vertices, faces)
        n_faces = faces_i64.shape[0]

        # Validate cheap metadata arguments before running mesh topology checks.
        if materials is not None and not isinstance(materials, Material):
            mat_list = list(materials)
            if len(mat_list) != n_faces:
                raise ValueError(
                    f"Expected {n_faces} materials (one per wall), got {len(mat_list)}."
                )
            for mat in mat_list:
                if not isinstance(mat, Material):
                    raise TypeError(
                        f"Expected Material instances (got {type(mat).__name__})."
                    )
            materials = mat_list
        if wall_names is not None:
            wall_names = tuple(str(n) for n in wall_names)
            if len(wall_names) != n_faces:
                raise ValueError(
                    f"Expected {n_faces} wall names, got {len(wall_names)}."
                )

        faces_arr = _orient_and_validate_mesh(
            verts, faces_i64, auto_orient=auto_orient, validate=validate, tol=tol
        )

        tri_corners = verts[faces_arr]  # (n_faces, 3, 3)
        wall_corners = [tri_corners[i] for i in range(n_faces)]
        return cls(
            wall_corners,
            materials=materials,
            wall_names=wall_names,
            mesh_vertices=verts,
            mesh_faces=faces_arr,
            validate=False,
        )

    @classmethod
    def from_floorplan(
        cls,
        corners_2d,
        height: float,
        *,
        materials: Optional[Union[Material, Sequence[Material]]] = None,
        floor_material: Optional[Material] = None,
        ceiling_material: Optional[Material] = None,
        v_vec=None,
    ) -> "RoomGeometry":
        """
        Construct a 3D ``RoomGeometry`` by extruding a 2D polygonal floorplan.

        Parameters
        ----------
        corners_2d : array_like, shape (N, 2)
            Row-major 2D polygon vertices of the room floorplan (``N >= 3``).
            Winding order is normalized automatically so all wall normals point
            outward.
        height : float
            Extrusion height in meters (must be strictly positive).
        materials : Material or sequence of Material, optional
            Material for the side walls (either a single ``Material`` applied to
            all walls, or a sequence of length ``N``). When a single ``Material``
            is given and ``floor_material`` / ``ceiling_material`` are omitted,
            it is also used for the floor and ceiling.
        floor_material : Material, optional
            Material for the floor (defaults to ``materials`` when a single
            ``Material`` is passed, else totally reflective ``Material(0.0)``).
        ceiling_material : Material, optional
            Material for the ceiling (defaults to ``materials`` when a single
            ``Material`` is passed, else totally reflective ``Material(0.0)``).
        v_vec : array_like, shape (3,), optional
            Extrusion direction vector (default: ``[0, 0, 1]``).
        """
        pts = np.asarray(corners_2d, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            raise ValueError(
                "`corners_2d` must have row-major shape (N, 2) with N >= 3 "
                f"(got {pts.shape})."
            )
        if not np.all(np.isfinite(pts)):
            raise ValueError("`corners_2d` must contain only finite values.")
        height_val = float(height)
        if not np.isfinite(height_val) or height_val <= 0.0:
            raise ValueError(f"`height` must be positive (got {height}).")

        if v_vec is None:
            v_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            v_arr = np.asarray(v_vec, dtype=np.float64)
            if v_arr.shape != (3,) or not np.all(np.isfinite(v_arr)) or v_arr[2] <= 0.0:
                raise ValueError(
                    "`v_vec` must be a finite 3D vector of shape (3,) with "
                    "positive z component (`v_vec[2] > 0`)."
                )
            v_arr = v_arr / float(np.linalg.norm(v_arr))

        n_sides = pts.shape[0]
        edge_lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        if np.any(edge_lens <= 1e-12):
            raise ValueError(
                "Floorplan polygon contains duplicate consecutive vertices (zero-length edge)."
            )

        # Normalize floorplan winding to counter-clockwise in XY so side walls
        # and ceiling/floor have outward-pointing normals.
        signed_area = float(libroom.area_2d_polygon(pts.T.astype(np.float32)))
        flipped = False
        if signed_area < 0.0:
            pts = pts[::-1].copy()
            flipped = True
        elif signed_area == 0.0:
            raise ValueError("Floorplan polygon has zero area.")

        # Resolve materials.
        if materials is None:
            side_mats = [Material(0.0, 0.0) for _ in range(n_sides)]
            default_cap = Material(0.0, 0.0)
        elif isinstance(materials, Material):
            side_mats = [materials for _ in range(n_sides)]
            default_cap = materials
        else:
            side_mats = list(materials)
            if len(side_mats) != n_sides:
                raise ValueError(
                    f"Expected {n_sides} side-wall materials (got {len(side_mats)})."
                )
            if flipped:
                # Edge i connected old pts[i] -> pts[(i+1)%n]; reversing vertices
                # maps old edge i to new edge (n - 2 - i) % n.
                side_mats = [
                    side_mats[(n_sides - 2 - i) % n_sides] for i in range(n_sides)
                ]
            default_cap = Material(0.0, 0.0)

        floor_mat = default_cap if floor_material is None else floor_material
        ceil_mat = default_cap if ceiling_material is None else ceiling_material

        shift = height_val * v_arr
        floor_pts_3d = np.column_stack([pts, np.zeros(n_sides, dtype=np.float64)])
        ceil_pts_3d = floor_pts_3d + shift

        wall_corners = []
        wall_mats = []
        wall_names = []
        for i in range(n_sides):
            j = (i + 1) % n_sides
            quad = np.vstack(
                [floor_pts_3d[i], floor_pts_3d[j], ceil_pts_3d[j], ceil_pts_3d[i]]
            )
            wall_corners.append(quad)
            wall_mats.append(side_mats[i])
            wall_names.append(f"wall_{i}")

        # Floor needs clockwise winding (normal pointing -z); ceiling is CCW (+z).
        wall_corners.append(floor_pts_3d[::-1].copy())
        wall_mats.append(floor_mat)
        wall_names.append("floor")

        wall_corners.append(ceil_pts_3d.copy())
        wall_mats.append(ceil_mat)
        wall_names.append("ceiling")

        return cls(
            wall_corners, materials=wall_mats, wall_names=wall_names, validate=False
        )

    @classmethod
    def from_walls(
        cls,
        walls: Sequence[libroom.Wall],
        center_freqs: Optional[Sequence[float]] = None,
        *,
        validate: bool = False,
        tol: float = 1e-5,
    ) -> "RoomGeometry":
        """
        Construct a ``RoomGeometry`` from legacy 3D ``libroom.Wall`` objects.

        Parameters
        ----------
        walls : sequence of libroom.Wall
            Legacy 3D wall objects.
        center_freqs : sequence of float, optional
            Octave band center frequencies (required for multi-band walls).
        validate : bool, optional
            If ``True``, run full geometric validation after construction
            (default: ``False`` for backwards compatibility with legacy rooms).
        tol : float, optional
            Non-negative geometric tolerance in meters (default: ``1e-5``).
        """
        wall_corners = []
        materials = []
        wall_names = []
        for i, w in enumerate(walls):
            if w.dim != 3:
                raise ValueError(f"RoomGeometry is 3D-only; wall {i} has dim={w.dim}.")
            wall_corners.append(np.asarray(w.corners, dtype=np.float64).T)
            abs_arr = np.asarray(w.absorption, dtype=np.float64)
            scat_arr = np.asarray(w.scatter, dtype=np.float64)
            if abs_arr.size == 1 and scat_arr.size == 1:
                mat = Material(
                    energy_absorption=float(abs_arr.item()),
                    scattering=float(scat_arr.item()),
                )
            else:
                if center_freqs is None:
                    raise ValueError(
                        "`center_freqs` is required when converting multi-band "
                        "libroom.Wall objects to RoomGeometry."
                    )
                mat = Material(
                    energy_absorption={
                        "coeffs": abs_arr.tolist(),
                        "center_freqs": list(center_freqs),
                    },
                    scattering={
                        "coeffs": scat_arr.tolist(),
                        "center_freqs": list(center_freqs),
                    },
                )
            materials.append(mat)
            wall_names.append(w.name if w.name else f"wall_{i}")
        return cls(
            wall_corners,
            materials=materials,
            wall_names=wall_names,
            validate=validate,
            tol=tol,
        )

    @property
    def wall_corners(self) -> Tuple[np.ndarray, ...]:
        """Tuple of wall polygon vertex arrays, each of shape ``(K_i, 3)``."""
        return self._wall_corners

    @property
    def materials(self) -> Tuple[Material, ...]:
        """Tuple of unresampled ``Material`` objects, one per wall."""
        return self._materials

    @property
    def wall_names(self) -> Tuple[str, ...]:
        """Tuple of wall names."""
        return self._wall_names

    @property
    def wall_name_to_index(self) -> Mapping[str, int]:
        """Read-only mapping from wall name to wall index."""
        return self._wall_name_to_idx

    @property
    def n_walls(self) -> int:
        return len(self._wall_corners)

    @property
    def mesh_vertices(self) -> Optional[np.ndarray]:
        return self._mesh_vertices

    @property
    def mesh_faces(self) -> Optional[np.ndarray]:
        return self._mesh_faces

    @property
    def wall_areas(self) -> np.ndarray:
        """1D read-only array of wall areas in m^2."""
        return self._wall_areas

    @property
    def surface_area(self) -> float:
        """Total surface area of all walls in m^2."""
        return float(np.sum(self._wall_areas))

    @property
    def volume(self) -> float:
        """Room volume in m^3."""
        return self._volume

    @property
    def bbox(self) -> np.ndarray:
        """Axis-aligned bounding box of shape ``(2, 3)``: ``[[xmin, ymin, zmin], [xmax, ymax, zmax]]``."""
        return self._bbox

    @property
    def is_convex(self) -> bool:
        """True if the room geometry is convex (allows skipping occlusion tests)."""
        if self._is_convex is None:
            self._is_convex = _is_convex_3d(self._wall_corners)
        return self._is_convex

    @property
    def is_multi_band(self) -> bool:
        """True if any wall has frequency-dependent absorption or scattering."""
        return any(not m.is_freq_flat() for m in self._materials)

    def _get_query_cpp_geometry(self) -> libroom.Geometry:
        if self._query_cpp_geo is None:
            with self._query_lock:
                if self._query_cpp_geo is None:
                    self._query_cpp_geo = self.compile(octave_bands=None)
        return self._query_cpp_geo

    def compile(self, octave_bands=None) -> libroom.Geometry:
        """
        Compile this geometry into an immutable C++ ``libroom.Geometry``
        (with BVH built for general meshes).

        Caller materials are never mutated.
        """
        multi_band = self.is_multi_band
        if multi_band and octave_bands is None:
            # Build a geometry-only version with flat dummy absorption for
            # purely geometric queries (e.g., is_inside).
            walls = [
                libroom.Wall(
                    self._wall_corners[i].T.astype(np.float32),
                    np.zeros(1, dtype=np.float32),
                    np.zeros(1, dtype=np.float32),
                    self._wall_names[i],
                )
                for i in range(self.n_walls)
            ]
        else:
            # Resample each unique material copy once.
            cache = {}
            walls = []
            for i in range(self.n_walls):
                mat = self._materials[i]
                key = id(mat)
                if key not in cache:
                    mat_copy = _clone_material(mat)
                    if multi_band:
                        mat_copy.resample(octave_bands)
                    cache[key] = (
                        np.asarray(mat_copy.absorption_coeffs, dtype=np.float32),
                        np.asarray(mat_copy.scattering_coeffs, dtype=np.float32),
                    )
                abs_c, scat_c = cache[key]
                walls.append(
                    libroom.Wall(
                        self._wall_corners[i].T.astype(np.float32),
                        abs_c,
                        scat_c,
                        self._wall_names[i],
                    )
                )

        return libroom.Geometry(walls, self.is_convex)

    def is_inside(
        self, points, include_borders: bool = True
    ) -> Union[bool, np.ndarray]:
        """
        Test whether 3D point(s) lie inside the room.

        Parameters
        ----------
        points : array_like, shape (3,) or (N, 3)
            Single point or row-major batch of 3D points.
        include_borders : bool, optional
            If ``True`` (default), points on walls count as inside.

        Returns
        -------
        bool or ndarray of bool
            Scalar ``bool`` for shape ``(3,)``, or 1D boolean array of shape
            ``(N,)`` for shape ``(N, 3)``.
        """
        pts = np.asarray(points, dtype=np.float64)
        cpp_geo = self._get_query_cpp_geometry()
        if pts.ndim == 1:
            if pts.shape != (3,):
                raise ValueError(f"Point must have shape (3,) (got {pts.shape}).")
            return bool(cpp_geo.contains(pts.astype(np.float32), include_borders))
        if pts.ndim == 2 and pts.shape[1] == 3:
            return np.array(
                [
                    cpp_geo.contains(pts[i].astype(np.float32), include_borders)
                    for i in range(pts.shape[0])
                ],
                dtype=bool,
            )
        raise ValueError(f"`points` must have shape (3,) or (N, 3) (got {pts.shape}).")

    def rt60_theory(
        self,
        formula: str = "sabine",
        *,
        medium: Optional[Medium] = None,
        per_band: bool = False,
        fs: Union[int, float] = 16000,
        rir_config: Optional[RIRConfig] = None,
    ) -> Union[float, np.ndarray]:
        """
        Compute the theoretical reverberation time (RT60) of the room.

        Parameters
        ----------
        formula : {"sabine", "eyring"}, optional
            Formula to use (default: ``"sabine"``).
        medium : Medium, optional
            Acoustic medium providing speed of sound and optional air
            absorption. Defaults to ``Medium()`` (``c=343.0`` m/s, no air
            absorption).
        per_band : bool, optional
            If ``True``, return a 1D array of per-band RT60 values. If
            ``False`` (default), return a single broadband scalar (computed via
            the exact theoretical multiband Schroeder EDC for multiband rooms).
        fs : int or float, optional
            Sampling frequency in Hz used to define octave bands when multiband
            materials or air absorption are active (default: ``16000``).
        rir_config : RIRConfig, optional
            Provides octave-band filterbank settings when multiband.
        """
        med = Medium() if medium is None else medium
        cfg = RIRConfig() if rir_config is None else rir_config

        use_multi_band = self.is_multi_band or med.has_air_absorption
        if use_multi_band:
            octave_bands = AntoniOctaveFilterBank(
                fs=fs,
                n_fft=cfg.octave_bands_n_fft,
                base_frequency=cfg.octave_bands_base_freq,
                slope=0,
            )
            bandwidths = np.asarray(octave_bands.get_bw(), dtype=np.float64)
            air_abs = med.get_air_absorption_coeffs(octave_bands)
            cache = {}
            wall_abs = []
            for mat in self._materials:
                key = id(mat)
                if key not in cache:
                    mc = _clone_material(mat)
                    mc.resample(octave_bands)
                    cache[key] = np.asarray(mc.absorption_coeffs, dtype=np.float64)
                wall_abs.append(cache[key])
        else:
            bandwidths = np.array([1.0], dtype=np.float64)
            air_abs = None
            wall_abs = [
                np.asarray(m.absorption_coeffs, dtype=np.float64)
                for m in self._materials
            ]

        V = self.volume
        areas = self._wall_areas
        S = float(np.sum(areas))
        c = med.speed_of_sound

        if formula == "eyring":
            rt60_fn = rt60_eyring
        elif formula == "sabine":
            rt60_fn = rt60_sabine
        else:
            raise ValueError(
                f"Only 'sabine' and 'eyring' formulas are supported (got {formula!r})."
            )

        rt60_bands = np.empty(len(bandwidths), dtype=np.float64)
        for i in range(len(bandwidths)):
            m = 0.0 if air_abs is None else float(air_abs[i])
            a_avg = (
                sum(
                    float(areas[w])
                    * float(wall_abs[w][i if wall_abs[w].size > 1 else 0])
                    for w in range(self.n_walls)
                )
                / S
            )
            rt60_bands[i] = rt60_fn(S, V, a_avg, m, c)

        if per_band:
            return rt60_bands

        if len(rt60_bands) == 1:
            return float(rt60_bands[0])

        if np.any(np.isinf(rt60_bands)):
            return float("inf")
        if np.any(np.isnan(rt60_bands)):
            return float("nan")

        pos = rt60_bands > 0.0
        if not np.any(pos):
            return 0.0

        T_pos = rt60_bands[pos]
        bw_pos = bandwidths[pos]
        t_min = float(np.min(T_pos))
        t_max = float(np.max(T_pos))
        if t_max - t_min <= 1e-12 * max(1.0, t_max):
            return t_max

        weights = bw_pos * T_pos
        weights = weights / np.sum(weights)
        rates = 6.0 * np.log(10.0) / T_pos

        def _solve_edc_db(level_db: float) -> float:
            target = 10.0 ** (-level_db / 10.0)
            lo = (level_db / 60.0) * t_min
            hi = (level_db / 60.0) * t_max
            return brentq(
                lambda t: float(np.dot(weights, np.exp(-rates * t))) - target,
                lo,
                hi,
                xtol=1e-12,
                rtol=1e-12,
            )

        return float(_solve_edc_db(65.0) - _solve_edc_db(5.0))

    def validate(
        self,
        *,
        check_watertight: bool = True,
        check_normals: bool = True,
        tol: float = 1e-5,
    ) -> GeometryValidationReport:
        """
        Validate this geometry against acoustic simulator assumptions.

        Checks non-degeneracy, planarity, duplicate walls/faces, watertightness
        (no open leaks), manifoldness, positive enclosed volume, and outward-
        pointing normals.

        Parameters
        ----------
        check_watertight : bool, optional
            If ``True`` (default), require a closed, manifold boundary.
        check_normals : bool, optional
            If ``True`` (default), verify outward-pointing normals on every wall.
        tol : float, optional
            Geometric tolerance in meters (default: ``1e-5``).

        Returns
        -------
        GeometryValidationReport
        """
        if self._mesh_vertices is not None and self._mesh_faces is not None:
            return validate_mesh(
                self._mesh_vertices,
                self._mesh_faces,
                check_watertight=check_watertight,
                check_normals=check_normals,
                tol=tol,
            )
        return _validate_walls(
            self._wall_corners,
            check_watertight=check_watertight,
            check_normals=check_normals,
            tol=tol,
            cpp_geo=self._query_cpp_geo,
        )

    def oriented(self, *, tol: float = 1e-5) -> "RoomGeometry":
        """
        Return a ``RoomGeometry`` with all walls/faces oriented so normals
        point outward from the enclosed acoustic air volume.

        Returns ``self`` unchanged if all walls are already oriented outward.
        """
        if self._mesh_vertices is not None and self._mesh_faces is not None:
            oriented_faces, flipped = orient_mesh(
                self._mesh_vertices, self._mesh_faces, tol=tol
            )
            if not np.any(flipped):
                return self
            return RoomGeometry.from_mesh(
                self._mesh_vertices,
                oriented_faces,
                materials=self._materials,
                wall_names=self._wall_names,
                validate=False,
            )

        oriented_corners, flipped = _orient_walls(
            self._wall_corners, tol=tol, cpp_geo=self._query_cpp_geo
        )
        if not np.any(flipped):
            return self
        return RoomGeometry(
            oriented_corners,
            materials=self._materials,
            wall_names=self._wall_names,
            validate=False,
        )

    def plot(self, **kwargs):
        """Plot this geometry using :py:func:`plot_scene`."""
        from .plotting import plot_scene

        return plot_scene(self, **kwargs)


class ShoeBoxGeometry(RoomGeometry):
    """
    Immutable 3D axis-aligned parallelepipedic (shoebox) room geometry.

    Compiles to the fast analytical shoebox ISM and slab ray tracer in C++.

    Parameters
    ----------
    dims : array_like, shape (3,)
        Room dimensions ``[Lx, Ly, Lz]`` in meters (strictly positive).
    materials : Material or dict[str, Material], optional
        Single ``Material`` applied to all 6 faces, or a ``dict`` with keys
        ``"west"``, ``"east"``, ``"south"``, ``"north"``, ``"floor"``,
        ``"ceiling"``. Defaults to totally reflective walls.
    """

    is_shoebox: bool = True

    def __init__(
        self,
        dims,
        materials: Optional[Union[Material, Mapping[str, Material]]] = None,
    ):
        dims_arr = np.asarray(dims, dtype=np.float64)
        if dims_arr.ndim != 1 or dims_arr.shape != (3,):
            raise ValueError(
                f"ShoeBoxGeometry `dims` must have shape (3,) (got {dims_arr.shape})."
            )
        if not np.all(np.isfinite(dims_arr)) or np.any(dims_arr <= 0.0):
            raise ValueError(
                f"ShoeBoxGeometry `dims` must be strictly positive (got {dims_arr})."
            )
        dims_ro = dims_arr.copy()
        dims_ro.setflags(write=False)
        self._dims: np.ndarray = dims_ro

        if materials is None:
            mat_seq = [Material(0.0, 0.0) for _ in SHOEBOX_WALL_NAMES]
        elif isinstance(materials, Material):
            mat_seq = [materials for _ in SHOEBOX_WALL_NAMES]
        elif isinstance(materials, Mapping):
            missing = [k for k in SHOEBOX_WALL_NAMES if k not in materials]
            if missing:
                raise ValueError(
                    f"ShoeBoxGeometry `materials` dict is missing keys: {missing}."
                )
            mat_seq = [materials[k] for k in SHOEBOX_WALL_NAMES]
        else:
            raise TypeError(
                "`materials` must be a Material, a dict of 6 named Materials, or None."
            )

        corners = _shoebox_wall_corners(dims_ro)
        super().__init__(
            corners, materials=mat_seq, wall_names=SHOEBOX_WALL_NAMES, validate=False
        )
        self._volume = float(np.prod(dims_ro))
        self._is_convex = True

    def validate(
        self,
        *,
        check_watertight: bool = True,
        check_normals: bool = True,
        tol: float = 1e-5,
    ) -> GeometryValidationReport:
        _validate_tol(tol)
        return GeometryValidationReport(
            is_valid=True,
            is_watertight=True,
            is_manifold=True,
            is_oriented_outward=True,
            volume=self._volume,
            n_walls=6,
            n_components=1,
            n_boundary_edges=0,
            n_non_manifold_edges=0,
            degenerate_walls=(),
            non_planar_walls=(),
            duplicate_walls=(),
            inward_walls=(),
            inconsistent_edges=0,
            errors=(),
            warnings=(),
        )

    def oriented(self, *, tol: float = 1e-5) -> "ShoeBoxGeometry":
        _validate_tol(tol)
        return self

    @property
    def dims(self) -> np.ndarray:
        """Read-only 1D array ``[Lx, Ly, Lz]`` in meters."""
        return self._dims

    @property
    def materials_dict(self) -> Mapping[str, Material]:
        """Read-only mapping from shoebox face name to ``Material``."""
        return MappingProxyType(
            {name: self._materials[i] for i, name in enumerate(SHOEBOX_WALL_NAMES)}
        )

    def compile(self, octave_bands=None) -> libroom.Geometry:
        multi_band = self.is_multi_band
        if multi_band and octave_bands is None:
            abs_arr = np.zeros((1, 6), dtype=np.float32)
            scat_arr = np.zeros((1, 6), dtype=np.float32)
        else:
            resampled = []
            for mat in self._materials:
                mc = _clone_material(mat)
                if multi_band:
                    mc.resample(octave_bands)
                resampled.append(mc)
            abs_arr = np.array(
                [m.absorption_coeffs for m in resampled], dtype=np.float32
            ).T
            scat_arr = np.array(
                [m.scattering_coeffs for m in resampled], dtype=np.float32
            ).T
        return libroom.Geometry(self._dims.astype(np.float32), abs_arr, scat_arr)

    def is_inside(
        self, points, include_borders: bool = True
    ) -> Union[bool, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            if pts.shape != (3,):
                raise ValueError(f"Point must have shape (3,) (got {pts.shape}).")
            if include_borders:
                return bool(np.all(pts >= 0.0) and np.all(pts <= self._dims))
            return bool(np.all(pts > 0.0) and np.all(pts < self._dims))
        if pts.ndim == 2 and pts.shape[1] == 3:
            if include_borders:
                return np.all((pts >= 0.0) & (pts <= self._dims[None, :]), axis=1)
            return np.all((pts > 0.0) & (pts < self._dims[None, :]), axis=1)
        raise ValueError(f"`points` must have shape (3,) or (N, 3) (got {pts.shape}).")


class AnechoicGeometry(RoomGeometry):
    """
    Immutable 3D free-field (anechoic) geometry with no walls.

    Direct-path propagation only; ray tracing is not applicable.
    """

    is_anechoic: bool = True
    is_shoebox: bool = False

    def __init__(self):
        self._wall_corners = ()
        self._materials = ()
        self._wall_names = ()
        self._wall_name_to_idx = MappingProxyType({})
        self._mesh_vertices = None
        self._mesh_faces = None
        empty = np.zeros(0, dtype=np.float64)
        empty.setflags(write=False)
        self._wall_areas = empty
        self._volume = float("inf")
        bbox = np.array(
            [[-np.inf, -np.inf, -np.inf], [np.inf, np.inf, np.inf]],
            dtype=np.float64,
        )
        bbox.setflags(write=False)
        self._bbox = bbox
        self._query_lock = threading.Lock()
        self._query_cpp_geo = None
        self._is_convex = True

    def compile(self, octave_bands=None):
        return None

    def validate(
        self,
        *,
        check_watertight: bool = True,
        check_normals: bool = True,
        tol: float = 1e-5,
    ) -> GeometryValidationReport:
        _validate_tol(tol)
        return GeometryValidationReport(
            is_valid=True,
            is_watertight=True,
            is_manifold=True,
            is_oriented_outward=True,
            volume=float("inf"),
            n_walls=0,
            n_components=0,
            n_boundary_edges=0,
            n_non_manifold_edges=0,
            degenerate_walls=(),
            non_planar_walls=(),
            duplicate_walls=(),
            inward_walls=(),
            inconsistent_edges=0,
            errors=(),
            warnings=(),
        )

    def oriented(self, *, tol: float = 1e-5) -> "AnechoicGeometry":
        _validate_tol(tol)
        return self

    def is_inside(
        self, points, include_borders: bool = True
    ) -> Union[bool, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            if pts.shape != (3,):
                raise ValueError(f"Point must have shape (3,) (got {pts.shape}).")
            return bool(np.all(np.isfinite(pts)))
        if pts.ndim == 2 and pts.shape[1] == 3:
            return np.all(np.isfinite(pts), axis=1)
        raise ValueError(f"`points` must have shape (3,) or (N, 3) (got {pts.shape}).")

    def rt60_theory(
        self,
        formula: str = "sabine",
        *,
        medium: Optional[Medium] = None,
        per_band: bool = False,
        fs: Union[int, float] = 16000,
        rir_config: Optional[RIRConfig] = None,
    ) -> Union[float, np.ndarray]:
        if formula not in ("sabine", "eyring"):
            raise ValueError(
                f"Only 'sabine' and 'eyring' formulas are supported (got {formula!r})."
            )
        if per_band:
            med = Medium() if medium is None else medium
            if med.has_air_absorption:
                cfg = RIRConfig() if rir_config is None else rir_config
                octave_bands = AntoniOctaveFilterBank(
                    fs=fs,
                    n_fft=cfg.octave_bands_n_fft,
                    base_frequency=cfg.octave_bands_base_freq,
                    slope=0,
                )
                return np.zeros(octave_bands.n_bands, dtype=np.float64)
            return np.zeros(1, dtype=np.float64)
        return 0.0
