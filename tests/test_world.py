"""Tests for mad.world.hex_grid — HexGrid, HexGridConfig, Cell."""

import numpy as np
import pytest

from mad.objs.base import MovableObj
from mad.objs.planets import Planet, PlanetConfig
from mad.configs.planets_cfg import EARTH_SETTINGS
from mad.world.hex_grid import HexGridConfig

# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def earth():
    cfg = dict(EARTH_SETTINGS)
    cfg["position"] = [0.0, 0.0, 0.0]
    return Planet(PlanetConfig(**cfg))


@pytest.fixture
def grid(earth):
    return HexGridConfig(frequency=3).create(earth)


# ---------------------------------------------------------------------------
# Mesh topology
# ---------------------------------------------------------------------------


class TestGridTopology:
    @pytest.mark.parametrize("frequency", [1, 2, 3, 4])
    def test_cell_count_formula(self, earth, frequency):
        g = HexGridConfig(frequency=frequency).create(earth)
        assert g.n_cells == 10 * frequency**2 + 2

    @pytest.mark.parametrize("frequency", [1, 2, 3, 4])
    def test_always_twelve_pentagons(self, earth, frequency):
        g = HexGridConfig(frequency=frequency).create(earth)
        assert g.n_pentagons == 12

    def test_non_pentagons_are_hexagons(self, grid):
        for cell in grid.cells:
            assert cell.is_pentagon or len(cell.vertices) == 6

    def test_neighbor_count_matches_polygon_sides(self, grid):
        for cell in grid.cells:
            assert len(cell.neighbor_ids) == len(cell.vertices)

    def test_neighbors_are_symmetric(self, grid):
        for cell in grid.cells:
            for neighbor_id in cell.neighbor_ids:
                assert cell.id in grid.cell_by_id(neighbor_id).neighbor_ids

    def test_invalid_frequency_raises(self, earth):
        with pytest.raises(ValueError):
            HexGridConfig(frequency=0).create(earth)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


class TestGridGeometry:
    def test_cell_centers_on_surface(self, grid, earth):
        for cell in grid.cells:
            dist = np.linalg.norm(cell.center - earth.position)
            assert dist == pytest.approx(earth.radius, rel=1e-6)

    def test_altitude_offsets_centers(self, earth):
        g = HexGridConfig(frequency=2, altitude=1000.0).create(earth)
        for cell in g.cells:
            dist = np.linalg.norm(cell.center - earth.position)
            assert dist == pytest.approx(earth.radius + 1000.0, rel=1e-6)

    def test_polygon_vertices_on_surface(self, grid, earth):
        for cell in grid.cells:
            radii = np.linalg.norm(cell.vertices - earth.position, axis=1)
            np.testing.assert_allclose(radii, earth.radius, rtol=1e-6)


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------


class TestLookups:
    def test_nearest_cell_returns_itself_for_center(self, grid):
        cell = grid.cells[10]
        found = grid.nearest_cell(cell.center)
        assert found.id == cell.id

    def test_neighbors_returns_cell_objects(self, grid):
        cell = grid.cells[0]
        neighbors = grid.neighbors(cell.id)
        assert {n.id for n in neighbors} == set(cell.neighbor_ids)

    def test_random_cell_is_deterministic_with_seed(self, grid):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        assert grid.random_cell(rng1).id == grid.random_cell(rng2).id


# ---------------------------------------------------------------------------
# Placement / occupancy
# ---------------------------------------------------------------------------


class TestPlacement:
    def test_place_snaps_object_to_cell_center(self, grid):
        obj = MovableObj(position=[1.0, 0.0, 0.0], name="Target")
        cell = grid.cells[5]
        grid.place(cell.id, obj)
        np.testing.assert_array_equal(obj.position, cell.center)
        assert grid.is_occupied(cell.id)
        assert obj in grid.occupants(cell.id)

    def test_place_rejects_second_occupant_by_default(self, grid):
        obj1 = MovableObj(position=[0.0, 0.0, 0.0], name="A")
        obj2 = MovableObj(position=[0.0, 0.0, 0.0], name="B")
        grid.place(0, obj1)
        with pytest.raises(ValueError):
            grid.place(0, obj2)

    def test_place_allows_multiple_when_requested(self, grid):
        obj1 = MovableObj(position=[0.0, 0.0, 0.0], name="A")
        obj2 = MovableObj(position=[0.0, 0.0, 0.0], name="B")
        grid.place(0, obj1)
        grid.place(0, obj2, allow_multiple=True)
        assert len(grid.occupants(0)) == 2

    def test_vacate_removes_single_object(self, grid):
        obj1 = MovableObj(position=[0.0, 0.0, 0.0], name="A")
        obj2 = MovableObj(position=[0.0, 0.0, 0.0], name="B")
        grid.place(0, obj1)
        grid.place(0, obj2, allow_multiple=True)
        grid.vacate(0, obj1)
        assert grid.occupants(0) == [obj2]

    def test_vacate_clears_all_occupants_when_no_object_given(self, grid):
        obj1 = MovableObj(position=[0.0, 0.0, 0.0], name="A")
        grid.place(0, obj1)
        grid.vacate(0)
        assert not grid.is_occupied(0)

    def test_random_cell_empty_only_excludes_occupied(self, grid):
        rng = np.random.default_rng(0)
        for cell_id in range(grid.n_cells - 1):
            grid.place(cell_id, MovableObj(position=[0.0, 0.0, 0.0], name=f"obj{cell_id}"))
        free_cell = grid.random_cell(rng, empty_only=True)
        assert free_cell.id == grid.n_cells - 1

    def test_random_cell_empty_only_raises_when_full(self, grid):
        for cell in grid.cells:
            grid.place(cell.id, MovableObj(position=[0.0, 0.0, 0.0], name=f"obj{cell.id}"))
        with pytest.raises(ValueError):
            grid.random_cell(empty_only=True)
