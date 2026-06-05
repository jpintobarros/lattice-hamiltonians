"""
hamiltonian.py
==============
Hamiltonian: declarative collection of terms, built into a sparse matrix.

Each term is a dict specifying:
  - "type"      : "single" | "boundary_product" | "sum" | "custom"
  - "q"         : cell dimension the term acts on
  - "op"        : operator name (str) or dict (for heterogeneous products)
  - "coupling"  : float / complex prefactor
  - "matrix"    : (only for type="custom") a prebuilt sparse matrix
"""

from __future__ import annotations
from typing import Any

import scipy.sparse as sp

from .hilbert import HilbertSpaceAssignment
from .operators import OperatorBuilder


class Hamiltonian:
    """
    Builds H = Σ_terms coupling * operator from a declarative list of terms.

    Parameters
    ----------
    hs : HilbertSpaceAssignment
    """

    def __init__(self, hs: HilbertSpaceAssignment) -> None:
        self.hs = hs
        self.builder = OperatorBuilder(hs)
        self._terms: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Term registration
    # ------------------------------------------------------------------

    def add_term(self, term: dict[str, Any]) -> "Hamiltonian":
        """
        Append a term. Returns self for chaining.

        Supported term types
        --------------------
        Single-body sum:
            {"type": "sum", "q": 1, "op": "Z", "coupling": -h}
            → -h * Σ_{links} Z_ℓ

        Boundary-product sum (e.g. plaquette):
            {"type": "boundary_product", "q": 2, "op": "X", "coupling": -J}
            → -J * Σ_p ∏_{ℓ∈∂p} X_ℓ   (DOF must live on (q-1)-cells)

        Custom prebuilt matrix:
            {"type": "custom", "matrix": sp.csr_matrix(...), "coupling": 1.0}
        """
        self._terms.append(term)
        return self

    def add_sum(self, q: int, op: str, coupling: float | complex = 1.0) -> "Hamiltonian":
        """Shorthand: Σ_{q-cells} coupling * op."""
        return self.add_term({"type": "sum", "q": q, "op": op, "coupling": coupling})

    def add_boundary_product(self, q: int, op: str, coupling: float | complex = 1.0) -> "Hamiltonian":
        """Shorthand: Σ_{q-cells p} coupling * ∏_{ℓ∈∂p} op."""
        return self.add_term({"type": "boundary_product", "q": q, "op": op, "coupling": coupling})

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> sp.csr_matrix:
        """Assemble and return the full sparse Hamiltonian matrix."""
        D = self.hs.total_dim
        H = sp.csr_matrix((D, D), dtype=complex)

        for term in self._terms:
            t = term["type"]
            c = term.get("coupling", 1.0)

            if t == "sum":
                H = H + self.builder.sum_over_cells(term["q"], term["op"], coupling=c)

            elif t == "boundary_product":
                H = H + self.builder.sum_boundary_products(term["q"], term["op"], coupling=c)

            elif t == "custom":
                H = H + c * term["matrix"]

            else:
                raise ValueError(f"Unknown term type: {t!r}")

        return H

    def __repr__(self) -> str:
        lines = [f"Hamiltonian ({len(self._terms)} terms, dim={self.hs.total_dim}):"]
        for i, t in enumerate(self._terms):
            lines.append(f"  [{i}] {t}")
        return "\n".join(lines)
