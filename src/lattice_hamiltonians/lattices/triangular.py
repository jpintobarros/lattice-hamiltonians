"""
lattices/triangular.py
======================
Build a CellComplex for an Lx × Ly triangular lattice.

Uses the standard "brick" embedding: vertices at (x, y),
with six neighbors per site (under PBC).  Each square unit cell is split
into two triangles by adding the diagonal from (x,y) to (x+1,y+1).
"""

from __future__ import annotations
from ..complex import CellComplex


def build_triangular_lattice(
    Lx: int,
    Ly: int,
    pbc_x: bool = True,
    pbc_y: bool = True,
    max_dim: int = 2,
) -> CellComplex:
    cx = CellComplex(max_dim=max_dim)

    def vid(x: int, y: int) -> int:
        return (x % Lx) + Lx * (y % Ly)

    # --- 0-cells ---
    for y in range(Ly):
        for x in range(Lx):
            cx.add_cell(0, frozenset({vid(x, y)}))

    if max_dim < 1:
        return cx

    # --- 1-cells ---
    def try_add_edge(x0, y0, x1, y1):
        if not pbc_x and (x0 % Lx != x0 or x1 % Lx != x1):
            return
        if not pbc_y and (y0 % Ly != y0 or y1 % Ly != y1):
            return
        u, v = vid(x0, y0), vid(x1, y1)
        if u != v:
            cx.add_cell(1, frozenset({u, v}), orientation=(u, v))

    for y in range(Ly):
        for x in range(Lx):
            try_add_edge(x, y, x+1, y)       # horizontal
            try_add_edge(x, y, x, y+1)       # vertical
            try_add_edge(x, y, x+1, y+1)     # diagonal

    if max_dim < 2:
        return cx

    # --- 2-cells: two triangles per unit cell ---
    for y in range(Ly):
        for x in range(Lx):
            if not pbc_x and x == Lx - 1:
                continue
            if not pbc_y and y == Ly - 1:
                continue
            # lower-left triangle
            cx.add_cell(2, frozenset({vid(x,y), vid(x+1,y), vid(x+1,y+1)}))
            # upper-right triangle
            cx.add_cell(2, frozenset({vid(x,y), vid(x,y+1), vid(x+1,y+1)}))

    return cx
