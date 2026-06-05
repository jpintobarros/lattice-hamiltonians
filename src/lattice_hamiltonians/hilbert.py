"""
hilbert.py
==========
Local Hilbert spaces and their assignment to cells of a CellComplex.

A LocalSpace describes what lives on a single cell: its dimension and a
dictionary of named operators (e.g. "X", "Y", "Z" for a qubit).

HilbertSpaceAssignment maps cell dimensions → LocalSpace, then provides:
  - total Hilbert space dimension
  - a canonical ordering of all active cells (tensor-factor index)
  - methods to embed a local operator into the full space
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from .complex import CellComplex


# ---------------------------------------------------------------------------
# Local spaces
# ---------------------------------------------------------------------------

class LocalSpace(ABC):
    """Base class for a local Hilbert space."""

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @property
    @abstractmethod
    def operators(self) -> dict[str, np.ndarray]:
        """Named local operators as dense matrices."""
        ...

    def op(self, name: str) -> np.ndarray:
        return self.operators[name]


class Qubit(LocalSpace):
    """Spin-1/2 / qubit: dim=2, operators X, Y, Z, +, -, Id."""

    @property
    def dim(self) -> int:
        return 2

    @property
    def operators(self) -> dict[str, np.ndarray]:
        return {
            "X":  np.array([[0, 1], [1, 0]], dtype=complex),
            "Y":  np.array([[0, -1j], [1j, 0]], dtype=complex),
            "Z":  np.array([[1, 0], [0, -1]], dtype=complex),
            "+":  np.array([[0, 1], [0, 0]], dtype=complex),
            "-":  np.array([[0, 0], [1, 0]], dtype=complex),
            "Id": np.eye(2, dtype=complex),
        }


class SpinHalf(Qubit):
    """Alias for Qubit; operators labelled Sx, Sy, Sz as well."""

    @property
    def operators(self) -> dict[str, np.ndarray]:
        d = super().operators
        d.update({
            "Sx": d["X"] / 2,
            "Sy": d["Y"] / 2,
            "Sz": d["Z"] / 2,
        })
        return d


class Boson(LocalSpace):
    """Truncated boson: dim = n_max+1, operators a, a†, n, Id."""

    def __init__(self, n_max: int) -> None:
        self.n_max = n_max

    @property
    def dim(self) -> int:
        return self.n_max + 1

    @property
    def operators(self) -> dict[str, np.ndarray]:
        d = self.n_max + 1
        a = np.diag(np.sqrt(np.arange(1, d)), k=1).astype(complex)
        return {
            "a":   a,
            "ad":  a.conj().T,
            "n":   np.diag(np.arange(d)).astype(complex),
            "Id":  np.eye(d, dtype=complex),
        }


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

class HilbertSpaceAssignment:
    """
    Assigns a LocalSpace to every q-cell for selected dimensions q.

    Parameters
    ----------
    cx : CellComplex
    assignment : dict[int, LocalSpace]
        Maps cell dimension q → LocalSpace that lives on every q-cell.
        E.g. {1: Qubit()} puts a qubit on every link.
    cell_filter : dict[int, list[int]] | None
        Optional: restrict active cells per dimension to a subset of indices.
        If None, all cells of the assigned dimensions are active.
    """

    def __init__(
        self,
        cx: CellComplex,
        assignment: dict[int, LocalSpace],
        cell_filter: dict[int, list[int]] | None = None,
    ) -> None:
        self.cx = cx
        self._local: dict[int, LocalSpace] = assignment

        # Build ordered list of (q, cell_idx) for all active cells
        self._active: list[tuple[int, int]] = []
        for q in sorted(assignment.keys()):
            if cell_filter and q in cell_filter:
                indices = cell_filter[q]
            else:
                indices = list(range(cx.num_cells(q)))
            for i in indices:
                self._active.append((q, i))

        # Map (q, cell_idx) → tensor-factor position
        self._factor_index: dict[tuple[int, int], int] = {
            cell: pos for pos, cell in enumerate(self._active)
        }

        self._dims: list[int] = [assignment[q].dim for q, _ in self._active]
        self._total_dim: int = int(np.prod(self._dims)) if self._dims else 1

    @property
    def n_factors(self) -> int:
        return len(self._active)

    @property
    def total_dim(self) -> int:
        return self._total_dim

    @property
    def dims(self) -> list[int]:
        return self._dims

    def factor_index(self, q: int, cell_idx: int) -> int:
        """Return the tensor-factor position of a given cell."""
        return self._factor_index[(q, cell_idx)]

    def active_cells(self, q: int) -> list[int]:
        """Return cell indices (in CellComplex) that are active for dimension q."""
        return [ci for qq, ci in self._active if qq == q]

    def local_space(self, q: int) -> LocalSpace:
        return self._local[q]

    def __repr__(self) -> str:
        lines = ["HilbertSpaceAssignment:"]
        for q, ls in self._local.items():
            n = len(self.active_cells(q))
            lines.append(f"  q={q}: {n} × {ls.__class__.__name__}(dim={ls.dim})")
        lines.append(f"  total dim = {self.total_dim}")
        return "\n".join(lines)
