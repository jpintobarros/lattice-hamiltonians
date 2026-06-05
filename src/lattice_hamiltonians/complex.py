"""
complex.py
==========
CellComplex: a combinatorial cell complex storing q-cells and boundary maps.

Conventions
-----------
- Cells are identified by frozensets of vertex indices (ints).
- Each dimension holds an ordered list so every cell has a stable integer index.
- Boundary maps ∂_q : C_q → C_{q-1} are scipy sparse matrices (int8, ±1/0).
- For q=2: the boundary is recorded explicitly at cell-insertion time via the
  `boundary_edges` argument, rather than inferred from vertex pairs.  This
  avoids picking up diagonals in non-simplicial cells (e.g. square plaquettes).
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp

Cell = frozenset[int]


class CellComplex:
    """
    Graded collection of cells with boundary maps.

    Parameters
    ----------
    max_dim : int
        Highest cell dimension (0=vertices, 1=edges, 2=faces, ...).
    """

    def __init__(self, max_dim: int = 2) -> None:
        self.max_dim = max_dim
        self._cells: list[list[Cell]] = [[] for _ in range(max_dim + 1)]
        self._cell_index: list[dict[Cell, int]] = [{} for _ in range(max_dim + 1)]
        self._edge_orientation: list[tuple[int, int]] = []      # one per 1-cell
        self._face_boundary: list[list[int]] = []                # one per 2-cell: list of edge indices
        self._face_boundary_signs: list[list[int]] = []          # matching signs
        self._boundary: list[sp.csr_matrix | None] = [None] * (max_dim + 1)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def add_cell(
        self,
        q: int,
        cell: Cell,
        orientation: tuple[int, ...] | None = None,
        boundary_edges: list[Cell] | None = None,
        boundary_signs: list[int] | None = None,
    ) -> int:
        """
        Add a q-cell; return its (possibly existing) index.

        Parameters
        ----------
        orientation : (src, tgt) for 1-cells; ignored otherwise.
        boundary_edges : for 2-cells, explicit list of bounding 1-cells
            (as frozensets).  Signs are determined from edge orientations.
            If None, falls back to inferring from vertex pairs (triangles only).
        """
        if q > self.max_dim:
            raise ValueError(f"q={q} exceeds max_dim={self.max_dim}")
        if cell in self._cell_index[q]:
            return self._cell_index[q][cell]

        idx = len(self._cells[q])
        self._cells[q].append(cell)
        self._cell_index[q][cell] = idx

        if q == 1:
            verts = sorted(cell)
            if orientation is not None:
                assert set(orientation) == set(cell)
                self._edge_orientation.append((orientation[0], orientation[1]))
            else:
                self._edge_orientation.append((verts[0], verts[1]))

        elif q == 2:
            if boundary_edges is not None:
                edge_indices, signs = [], []
                for i, e in enumerate(boundary_edges):
                    if e not in self._cell_index[1]:
                        raise ValueError(f"Boundary edge {e} not found in 1-cells")
                    e_idx = self._cell_index[1][e]
                    edge_indices.append(e_idx)
                    sign = boundary_signs[i] if boundary_signs is not None else 1
                    signs.append(sign)
                self._face_boundary.append(edge_indices)
                self._face_boundary_signs.append(signs)
            else:
                # Fallback: infer from vertex pairs (correct for triangles)
                verts = sorted(cell)
                edge_indices, signs = [], []
                for i in range(len(verts)):
                    for j in range(i + 1, len(verts)):
                        edge = frozenset({verts[i], verts[j]})
                        if edge in self._cell_index[1]:
                            e_idx = self._cell_index[1][edge]
                            src, tgt = self._edge_orientation[e_idx]
                            sign = 1 if (src, tgt) == (verts[i], verts[j]) else -1
                            edge_indices.append(e_idx)
                            signs.append(sign)
                self._face_boundary.append(edge_indices)
                self._face_boundary_signs.append(signs)

        self._boundary = [None] * (self.max_dim + 1)
        return idx

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def cells(self, q: int) -> list[Cell]:
        return self._cells[q]

    def num_cells(self, q: int) -> int:
        return len(self._cells[q])

    def cell_index(self, q: int, cell: Cell) -> int:
        return self._cell_index[q][cell]

    def has_cell(self, q: int, cell: Cell) -> bool:
        return cell in self._cell_index[q]

    # ------------------------------------------------------------------
    # Boundary maps
    # ------------------------------------------------------------------

    def boundary(self, q: int) -> sp.csr_matrix:
        """∂_q : C_q → C_{q-1}, shape (num_cells(q-1), num_cells(q))."""
        if q == 0:
            raise ValueError("∂_0 is not defined")
        if self._boundary[q] is not None:
            return self._boundary[q]
        if q == 1:
            self._boundary[1] = self._build_boundary_1()
        elif q == 2:
            self._boundary[2] = self._build_boundary_2()
        else:
            raise NotImplementedError(f"Boundary for q={q} not implemented")
        return self._boundary[q]

    def _build_boundary_1(self) -> sp.csr_matrix:
        n_v, n_e = self.num_cells(0), self.num_cells(1)
        rows, cols, data = [], [], []
        for e, (src, tgt) in enumerate(self._edge_orientation):
            rows += [src, tgt];  cols += [e, e];  data += [-1, 1]
        return sp.csr_matrix((data, (rows, cols)), shape=(n_v, n_e), dtype=np.int8)

    def _build_boundary_2(self) -> sp.csr_matrix:
        n_e, n_f = self.num_cells(1), self.num_cells(2)
        rows, cols, data = [], [], []
        for f_idx, (edge_indices, signs) in enumerate(
            zip(self._face_boundary, self._face_boundary_signs)
        ):
            for e_idx, sign in zip(edge_indices, signs):
                rows.append(e_idx); cols.append(f_idx); data.append(sign)
        return sp.csr_matrix((data, (rows, cols)), shape=(n_e, n_f), dtype=np.int8)

    def coboundary(self, q: int) -> sp.csr_matrix:
        """δ_q = (∂_{q+1})^T."""
        return self.boundary(q + 1).T

    # ------------------------------------------------------------------
    # Adjacency helpers
    # ------------------------------------------------------------------

    def cells_containing(self, q_sub: int, sub_cell: Cell, q_super: int) -> list[int]:
        """Indices of q_super-cells whose vertex set contains sub_cell."""
        return [i for i, c in enumerate(self._cells[q_super]) if sub_cell.issubset(c)]

    def boundary_cells(self, q: int, cell_idx: int) -> list[int]:
        """Indices of (q-1)-cells on the boundary of cell number cell_idx."""
        bd = self.boundary(q)
        return bd.getcol(cell_idx).nonzero()[0].tolist()

    def __repr__(self) -> str:
        lines = [f"CellComplex(max_dim={self.max_dim})"]
        for q in range(self.max_dim + 1):
            lines.append(f"  {q}-cells: {self.num_cells(q)}")
        return "\n".join(lines)
