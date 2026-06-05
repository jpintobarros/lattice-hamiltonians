"""
examples/toric_code.py
======================
Toric code on a square lattice: qubits on links.

H = -J * Σ_v A_v  -  K * Σ_p B_p

A_v = ∏_{ℓ ∊ star(v)} X_ℓ    (product over links touching vertex v)
B_p = ∏_{ℓ ∊ ∂p}    Z_ℓ    (product over links on plaquette boundary)
"""

from __future__ import annotations
import scipy.sparse as sp

from ..lattices.square import build_square_lattice
from ..hilbert import HilbertSpaceAssignment, Qubit
from ..operators import OperatorBuilder
from ..hamiltonian import Hamiltonian


def toric_code(L: int = 3, J: float = 1.0, K: float = 1.0):
    """
    Build the toric-code Hamiltonian on an L×L square lattice with PBC.

    Returns
    -------
    H_matrix : sp.csr_matrix
    hs       : HilbertSpaceAssignment  (for inspecting the Hilbert space)
    """
    cx = build_square_lattice(L, L, pbc_x=True, pbc_y=True, max_dim=2)
    hs = HilbertSpaceAssignment(cx, {1: Qubit()})
    builder = OperatorBuilder(hs)

    H = Hamiltonian(hs)

    # B_p = ∏_{ℓ∈∂p} Z_ℓ  — boundary product over 2-cells acting on 1-cells
    H.add_boundary_product(q=2, op="Z", coupling=-K)

    # A_v = ∏_{ℓ ∈ star(v)} X_ℓ
    # The star is the coboundary of a vertex: links containing v.
    # We build this term manually via OperatorBuilder.
    D = hs.total_dim
    Av_sum = sp.csr_matrix((D, D), dtype=complex)
    for v_idx in range(cx.num_cells(0)):
        v_cell = cx.cells(0)[v_idx]
        # links whose vertex set contains v_cell (i.e. star of v)
        star_links = cx.cells_containing(0, v_cell, 1)
        cells = [(1, li) for li in star_links]
        Av_sum += builder.product_on_cells(cells, "X")

    H.add_term({"type": "custom", "matrix": Av_sum, "coupling": -J})

    return H.build(), hs


if __name__ == "__main__":
    import numpy as np
    H, hs = toric_code(L=2)
    print(hs)
    print(f"H shape: {H.shape}, nnz: {H.nnz}")
    # Ground state energy (all stabilizers satisfied → E = -(#v + #p))
    vals = np.linalg.eigvalsh(H.toarray())
    print(f"Ground state energy: {vals[0]:.4f}")
