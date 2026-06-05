"""
lattices/square.py
==================
Build a CellComplex for an Lx × Ly square lattice.

Plaquette orientation: traverse loop v00->v10->v11->v01->v00.
Edge sign in ∂_2: +1 if edge orientation agrees with loop, -1 if against.
This guarantees ∂_1 ∘ ∂_2 = 0.
"""

from __future__ import annotations
from ..complex import CellComplex


def build_square_lattice(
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
    for y in range(Ly):
        for x in range(Lx):
            if pbc_x or x < Lx - 1:
                u, v = vid(x, y), vid(x + 1, y)
                if u != v:
                    cx.add_cell(1, frozenset({u, v}), orientation=(u, v))
            if pbc_y or y < Ly - 1:
                u, v = vid(x, y), vid(x, y + 1)
                if u != v:
                    cx.add_cell(1, frozenset({u, v}), orientation=(u, v))

    if max_dim < 2:
        return cx

    # --- 2-cells: plaquettes with oriented boundary ---
    # Loop direction: v00 -> v10 -> v11 -> v01 -> v00
    # Oriented boundary edges with signs:
    #   (v00, v10): bottom, sign +1
    #   (v10, v11): right,  sign +1
    #   (v11, v01): top,    sign -1  (edge stored as v01->v11, traversed backwards)
    #   (v01, v00): left,   sign -1  (edge stored as v00->v01, traversed backwards)
    for y in range(Ly):
        for x in range(Lx):
            if not pbc_x and x == Lx - 1:
                continue
            if not pbc_y and y == Ly - 1:
                continue
            v00 = vid(x,   y);    v10 = vid(x+1, y)
            v01 = vid(x,   y+1);  v11 = vid(x+1, y+1)
            corners = frozenset({v00, v10, v01, v11})

            # (edge frozenset, sign relative to loop)
            loop_edges = [
                (frozenset({v00, v10}), +1),  # bottom: loop goes v00->v10
                (frozenset({v10, v11}), +1),  # right:  loop goes v10->v11
                (frozenset({v01, v11}), -1),  # top:    loop goes v11->v01 (against stored v01->v11)
                (frozenset({v00, v01}), -1),  # left:   loop goes v01->v00 (against stored v00->v01)
            ]

            if not all(cx.has_cell(1, e) for e, _ in loop_edges):
                continue

            bounding = [e for e, _ in loop_edges]
            signs = [s for _, s in loop_edges]
            cx.add_cell(2, corners, boundary_edges=bounding, boundary_signs=signs)

    return cx
