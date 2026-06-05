"""
examples/tfim.py
================
Transverse-field Ising model on a square lattice: spins on vertices.

H = -J * Σ_{<ij>} Z_i Z_j  -  h * Σ_i X_i
"""

from __future__ import annotations
from ..lattices.square import build_square_lattice
from ..hilbert import HilbertSpaceAssignment, SpinHalf
from ..operators import OperatorBuilder
from ..hamiltonian import Hamiltonian
import scipy.sparse as sp


def tfim(Lx: int = 3, Ly: int = 3, J: float = 1.0, h: float = 1.0,
         pbc: bool = True):
    """
    Build the TFIM Hamiltonian on an Lx×Ly square lattice.

    Returns
    -------
    H_matrix : sp.csr_matrix
    hs       : HilbertSpaceAssignment
    """
    cx = build_square_lattice(Lx, Ly, pbc_x=pbc, pbc_y=pbc, max_dim=1)
    hs = HilbertSpaceAssignment(cx, {0: SpinHalf()})
    builder = OperatorBuilder(hs)

    # -h * Σ_i X_i
    H = Hamiltonian(hs)
    H.add_sum(q=0, op="X", coupling=-h)

    # -J * Σ_{<ij>} Z_i Z_j  — sum over links
    D = hs.total_dim
    ZZ_sum = sp.csr_matrix((D, D), dtype=complex)
    for e_idx, edge in enumerate(cx.cells(1)):
        verts = list(edge)
        ZZ = builder.product_on_cells([(0, verts[0]), (0, verts[1])], "Z")
        ZZ_sum += ZZ
    H.add_term({"type": "custom", "matrix": ZZ_sum, "coupling": -J})

    return H.build(), hs


if __name__ == "__main__":
    import numpy as np
    H, hs = tfim(Lx=3, Ly=3)
    print(hs)
    vals = np.linalg.eigvalsh(H.toarray())
    print(f"Ground state energy: {vals[0]:.6f}")
