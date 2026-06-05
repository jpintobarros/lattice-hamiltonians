"""
operators.py
============
OperatorBuilder: embeds local operators into the full many-body Hilbert space.

The full space is H = ⊗_k h_k where k runs over active cells in the canonical
order fixed by HilbertSpaceAssignment.

The core primitive is embed_on_factors(ops): given a dict {factor_idx: matrix},
build the operator that acts as matrix on factor k and as identity everywhere else.
All other methods call this.
"""

from __future__ import annotations
from typing import Iterable

import numpy as np
import scipy.sparse as sp

from .hilbert import HilbertSpaceAssignment


class OperatorBuilder:
    """
    Constructs sparse operators acting on the full Hilbert space.

    Parameters
    ----------
    hs : HilbertSpaceAssignment
    """

    def __init__(self, hs: HilbertSpaceAssignment) -> None:
        self.hs = hs
        self._id_cache: dict[int, sp.csr_matrix] = {}

    # ------------------------------------------------------------------
    # Core: arbitrary tensor-factor assignment
    # ------------------------------------------------------------------

    def embed_on_factors(self, ops: dict[int, np.ndarray | sp.spmatrix]) -> sp.csr_matrix:
        """
        Build a full-space operator acting as ops[k] on factor k and
        as identity on all other factors.

        Parameters
        ----------
        ops : dict[factor_index, local_matrix]
        """
        result = None
        for k, d in enumerate(self.hs.dims):
            mat = ops.get(k, self._identity(d))
            mat_sp = sp.csr_matrix(mat)
            result = mat_sp if result is None else sp.kron(result, mat_sp, format="csr")
        return result if result is not None else sp.eye(1, format="csr", dtype=complex)

    # ------------------------------------------------------------------
    # Single-cell operators
    # ------------------------------------------------------------------

    def single_cell(self, q: int, cell_idx: int, op_name: str) -> sp.csr_matrix:
        """
        Embed a named local operator acting on one cell into the full space.
        """
        k = self.hs.factor_index(q, cell_idx)
        local_op = self.hs.local_space(q).op(op_name)
        return self.embed_on_factors({k: local_op})

    # ------------------------------------------------------------------
    # Multi-cell product operators (e.g. plaquette = ∏_{ℓ ∈ ∂p} Z_ℓ)
    # ------------------------------------------------------------------

    def product_on_cells(
        self,
        cells: Iterable[tuple[int, int]],   # iterable of (q, cell_idx)
        op_names: str | dict[tuple[int, int], str],
    ) -> sp.csr_matrix:
        """
        Build ⊗_{cells} op_name acting on the specified cells.

        Parameters
        ----------
        cells : iterable of (q, cell_idx)
        op_names : str or dict
            If str, the same operator name is used for all cells.
            If dict, maps (q, cell_idx) → op_name.
        """
        ops: dict[int, np.ndarray] = {}
        for qc in cells:
            q, ci = qc
            name = op_names if isinstance(op_names, str) else op_names[qc]
            k = self.hs.factor_index(q, ci)
            local = self.hs.local_space(q).op(name)
            if k in ops:
                ops[k] = ops[k] @ local   # same factor: compose
            else:
                ops[k] = local
        return self.embed_on_factors(ops)

    # ------------------------------------------------------------------
    # Sums over all cells of a given dimension
    # ------------------------------------------------------------------

    def sum_over_cells(
        self,
        q: int,
        op_name: str,
        coupling: float | complex = 1.0,
    ) -> sp.csr_matrix:
        """
        Build coupling * Σ_{cells of dim q} op(cell).
        """
        total = sp.csr_matrix((self.hs.total_dim, self.hs.total_dim), dtype=complex)
        for ci in self.hs.active_cells(q):
            total = total + coupling * self.single_cell(q, ci, op_name)
        return total

    def sum_boundary_products(
        self,
        q_super: int,
        op_name: str,
        coupling: float | complex = 1.0,
    ) -> sp.csr_matrix:
        """
        For each q_super-cell p, build coupling * ∏_{ℓ ∈ ∂p} op(ℓ),
        summed over all q_super-cells.

        Example: q_super=2, op_name="Z" gives -J * Σ_p ∏_{ℓ∈∂p} Z_ℓ,
        the toric-code B_p operator (if DOF live on 1-cells).
        """
        q_sub = q_super - 1
        cx = self.hs.cx
        total = sp.csr_matrix((self.hs.total_dim, self.hs.total_dim), dtype=complex)
        for p_idx in range(cx.num_cells(q_super)):
            boundary_edge_indices = cx.boundary_cells(q_super, p_idx)
            cells = [(q_sub, ei) for ei in boundary_edge_indices]
            term = self.product_on_cells(cells, op_name)
            total = total + coupling * term
        return total

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def identity(self) -> sp.csr_matrix:
        return sp.eye(self.hs.total_dim, format="csr", dtype=complex)

    def _identity(self, d: int) -> sp.csr_matrix:
        if d not in self._id_cache:
            self._id_cache[d] = sp.eye(d, format="csr", dtype=complex)
        return self._id_cache[d]
