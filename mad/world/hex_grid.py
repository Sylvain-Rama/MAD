"""Hexagon/pentagon sphere grid for the gamified MAD world.

Builds a Goldberg-polyhedron-style grid over a ``Planet``'s surface: a dual
mesh of a subdivided icosahedron, made entirely of hexagonal cells except for
the 12 pentagonal cells centered on the original icosahedron vertices (the
classic "soccer ball" / geodesic-dome tiling). Each cell is a discrete
placement slot on the planet's surface, intended for game features such as
targets and launchers.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, asdict

from mad.objs.base import MovableObj
from mad.objs.planets import Planet
from mad.utils.base_utils import to_vec3

_PHI = (1.0 + np.sqrt(5.0)) / 2.0


def _icosahedron() -> tuple[NDArray, NDArray]:
    # Unit-sphere vertices (12, 3) and triangular faces (20, 3) of a regular icosahedron.
    verts = np.array(
        [
            [-1, _PHI, 0], [1, _PHI, 0], [-1, -_PHI, 0], [1, -_PHI, 0],
            [0, -1, _PHI], [0, 1, _PHI], [0, -1, -_PHI], [0, 1, -_PHI],
            [_PHI, 0, -1], [_PHI, 0, 1], [-_PHI, 0, -1], [-_PHI, 0, 1],
        ],
        dtype=float,
    )  # fmt: skip
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)

    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ]
    )  # fmt: skip
    return verts, faces


def _subdivide(base_verts: NDArray, base_faces: NDArray, frequency: int) -> tuple[NDArray, NDArray]:
    # Class-I geodesic subdivision of each triangular face into `frequency**2` smaller
    # triangles, re-projected onto the unit sphere. Shared edge points are cached so that
    # neighbouring faces end up sharing the same vertex indices.
    verts: list[NDArray] = []
    cache: dict[tuple, int] = {}

    def get_point(i0: int, i1: int, i2: int, face_id: int, wa: int, wb: int, wc: int) -> int:
        weights = [(i0, wa), (i1, wb), (i2, wc)]
        nonzero = [(v, w) for v, w in weights if w > 0]
        if len(nonzero) < 3:
            # On an edge (or an original vertex): shared across every face that touches it.
            nonzero.sort()
            key: tuple = ("shared", tuple(nonzero))
        else:
            # Strictly inside the face: never shared with another face.
            key = ("face", face_id, wa, wb)

        if key in cache:
            return cache[key]

        point = (wa * base_verts[i0] + wb * base_verts[i1] + wc * base_verts[i2]) / frequency
        point = point / np.linalg.norm(point)
        idx = len(verts)
        verts.append(point)
        cache[key] = idx
        return idx

    faces: list[tuple[int, int, int]] = []
    for face_id, (i0, i1, i2) in enumerate(base_faces):
        # Barycentric lattice point P(i, j), with weights (frequency-i-j, i, j) for (i0, i1, i2).
        grid: dict[tuple[int, int], int] = {}
        for i in range(frequency + 1):
            for j in range(frequency + 1 - i):
                grid[(i, j)] = get_point(i0, i1, i2, face_id, frequency - i - j, i, j)

        for i in range(frequency):
            for j in range(frequency - i):
                a, b, c = grid[(i, j)], grid[(i + 1, j)], grid[(i, j + 1)]
                faces.append((a, b, c))
                if i + j < frequency - 1:
                    d = grid[(i + 1, j + 1)]
                    faces.append((b, d, c))

    return np.array(verts), np.array(faces)


def _vertex_face_adjacency(n_vertices: int, faces: NDArray) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(n_vertices)]
    for face_id, (a, b, c) in enumerate(faces):
        adjacency[a].append(face_id)
        adjacency[b].append(face_id)
        adjacency[c].append(face_id)
    return adjacency


def _order_faces_around_vertex(vertex: int, face_ids: list[int], faces: NDArray) -> list[int]:
    # Faces incident to `vertex` form a closed fan. Each face contributes an edge between
    # its two non-`vertex` corners; walking that edge graph yields the cyclic face order.
    edge_graph: dict[int, list[tuple[int, int]]] = {}
    for face_id in face_ids:
        a, b = (v for v in faces[face_id] if v != vertex)
        edge_graph.setdefault(a, []).append((b, face_id))
        edge_graph.setdefault(b, []).append((a, face_id))

    start_face = face_ids[0]
    other_vertex = [v for v in faces[start_face] if v != vertex][1]

    ordered = [start_face]
    prev_face, current_vertex = start_face, other_vertex
    for _ in range(len(face_ids) - 1):
        (nv0, f0), (nv1, f1) = edge_graph[current_vertex]
        next_vertex, next_face = (nv0, f0) if f0 != prev_face else (nv1, f1)
        ordered.append(next_face)
        prev_face, current_vertex = next_face, next_vertex

    return ordered


@dataclass
class Cell:
    """A single hexagonal (or pentagonal) tile of a `HexGrid`.

    `center` is the on-surface point used to place objects; `vertices` is the polygon
    boundary (5 or 6 points on the sphere), ordered to form a simple (non self-intersecting) ring.
    """

    id: int
    center: NDArray
    vertices: NDArray
    neighbor_ids: tuple[int, ...]

    @property
    def is_pentagon(self) -> bool:
        return len(self.vertices) == 5


@dataclass
class HexGridConfig:
    """Configuration to build a hex/pentagon grid over a planet's surface.

    `frequency` controls the subdivision level of the underlying icosahedron: it yields
    `10 * frequency**2 + 2` cells in total, always including exactly 12 pentagons.
    """

    frequency: int = 4
    altitude: float = 0.0  # m above the planet's surface, for cell placement

    @property
    def to_dict(self):
        return asdict(self)

    def create(self, planet: Planet) -> "HexGrid":
        return HexGrid(self, planet)


class HexGrid:
    """Hex/pentagon grid of cells covering a planet's surface, usable as placement slots."""

    def __init__(self, config: HexGridConfig, planet: Planet):
        if config.frequency < 1:
            raise ValueError("frequency must be a positive integer.")
        self.config = config
        self.planet = planet
        self.cells: list[Cell] = self._build_cells()
        self._occupants: dict[int, list[MovableObj]] = {cell.id: [] for cell in self.cells}

    def _build_cells(self) -> list[Cell]:
        radius = self.planet.radius + self.config.altitude
        base_verts, base_faces = _icosahedron()
        verts, faces = _subdivide(base_verts, base_faces, self.config.frequency)
        adjacency = _vertex_face_adjacency(len(verts), faces)

        face_centroids = verts[faces].mean(axis=1)
        face_centroids /= np.linalg.norm(face_centroids, axis=1, keepdims=True)

        neighbor_sets: list[set[int]] = [set() for _ in range(len(verts))]
        for a, b, c in faces:
            neighbor_sets[a].update((b, c))
            neighbor_sets[b].update((a, c))
            neighbor_sets[c].update((a, b))

        cells = []
        for vertex_id in range(len(verts)):
            ordered_faces = _order_faces_around_vertex(vertex_id, adjacency[vertex_id], faces)
            polygon = face_centroids[ordered_faces] * radius + self.planet.position
            center = verts[vertex_id] * radius + self.planet.position
            cells.append(
                Cell(
                    id=vertex_id,
                    center=center,
                    vertices=polygon,
                    neighbor_ids=tuple(sorted(neighbor_sets[vertex_id])),
                )
            )
        return cells

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_pentagons(self) -> int:
        return sum(cell.is_pentagon for cell in self.cells)

    def cell_by_id(self, cell_id: int) -> Cell:
        return self.cells[cell_id]

    def neighbors(self, cell_id: int) -> list[Cell]:
        return [self.cells[n] for n in self.cells[cell_id].neighbor_ids]

    def nearest_cell(self, position: list[float] | NDArray) -> Cell:
        # Nearest cell by angular distance: the center whose direction from the planet
        # best aligns with `position`'s direction (works regardless of altitude).
        direction = to_vec3(position) - self.planet.position
        direction = direction / np.linalg.norm(direction)
        centers = np.array([cell.center for cell in self.cells]) - self.planet.position
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        best = int(np.argmax(centers @ direction))
        return self.cells[best]

    def random_cell(self, rng: np.random.Generator | None = None, empty_only: bool = False) -> Cell:
        rng = rng if rng is not None else np.random.default_rng()
        candidates = [cell for cell in self.cells if not empty_only or not self.is_occupied(cell.id)]
        if not candidates:
            raise ValueError("No available cell to pick from (empty_only=True and grid is full).")
        return candidates[int(rng.integers(len(candidates)))]

    def place(self, cell_id: int, obj: MovableObj, allow_multiple: bool = False) -> None:
        # Place `obj` at the cell's center; the object keeps its own identity/state.
        if not allow_multiple and self.is_occupied(cell_id):
            raise ValueError(f"Cell {cell_id} is already occupied. Pass allow_multiple=True to override.")
        obj.position = self.cells[cell_id].center.copy()
        self._occupants[cell_id].append(obj)

    def occupants(self, cell_id: int) -> list[MovableObj]:
        return list(self._occupants[cell_id])

    def is_occupied(self, cell_id: int) -> bool:
        return bool(self._occupants[cell_id])

    def vacate(self, cell_id: int, obj: MovableObj | None = None) -> None:
        # Remove `obj` from the cell, or clear every occupant if `obj` is None.
        if obj is None:
            self._occupants[cell_id].clear()
        else:
            self._occupants[cell_id] = [o for o in self._occupants[cell_id] if o != obj]
