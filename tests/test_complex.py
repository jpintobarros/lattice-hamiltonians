import pytest
import numpy as np
from lattice_hamiltonians.lattices.square import build_square_lattice


def test_square_3x3_pbc_cell_counts():
    cx = build_square_lattice(3, 3, pbc_x=True, pbc_y=True)
    assert cx.num_cells(0) == 9    # 9 vertices
    assert cx.num_cells(1) == 18   # 9 horizontal + 9 vertical
    assert cx.num_cells(2) == 9    # 9 plaquettes


def test_square_2x2_open_boundary():
    cx = build_square_lattice(2, 2, pbc_x=False, pbc_y=False)
    assert cx.num_cells(0) == 4
    assert cx.num_cells(1) == 4    # 2 horizontal + 2 vertical
    assert cx.num_cells(2) == 1


def test_boundary_map_shape():
    cx = build_square_lattice(3, 3, pbc_x=True, pbc_y=True)
    assert cx.boundary(1).shape == (cx.num_cells(0), cx.num_cells(1))
    assert cx.boundary(2).shape == (cx.num_cells(1), cx.num_cells(2))


@pytest.mark.parametrize("L", [2, 3, 4])
def test_boundary_squared_is_zero(L):
    """∂_1 ∘ ∂_2 = 0 (chain complex identity)."""
    cx = build_square_lattice(L, L, pbc_x=True, pbc_y=True)
    d2 = cx.boundary(2).toarray().astype(int)
    d1 = cx.boundary(1).toarray().astype(int)
    assert np.allclose(d1 @ d2, 0)


def test_boundary_squared_open():
    cx = build_square_lattice(4, 4, pbc_x=False, pbc_y=False)
    d2 = cx.boundary(2).toarray().astype(int)
    d1 = cx.boundary(1).toarray().astype(int)
    assert np.allclose(d1 @ d2, 0)
