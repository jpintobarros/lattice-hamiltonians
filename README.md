# lattice-hamiltonians

Generic construction of many-body Hamiltonians on cell complexes.  
Degrees of freedom (spins, qubits, bosons, …) can live on **any q-cell** of the lattice:
sites (0-cells), links (1-cells), plaquettes (2-cells), or higher.

## Quickstart

```bash
pip install git+https://github.com/YOU/lattice-hamiltonians.git
```

```python
from lattice_hamiltonians.lattices.square import build_square_lattice
from lattice_hamiltonians.hilbert import HilbertSpaceAssignment, Qubit
from lattice_hamiltonians.hamiltonian import Hamiltonian

# 1. geometry
cx = build_square_lattice(Lx=3, Ly=3, pbc=True)

# 2. put qubits on every link (toric-code style)
assignment = HilbertSpaceAssignment(cx, {1: Qubit()})

# 3. build Hamiltonian
H = Hamiltonian(assignment)
H.add_term("vertex", ...)   # Av  (star operator)
H.add_term("plaquette", ...) # Bp  (plaquette operator)
matrix = H.build()
```

## Architecture

```
CellComplex          — geometry: cells, boundary maps ∂_q
HilbertSpaceAssignment — which cells carry DOF and what kind
OperatorBuilder      — embed local operators into full Hilbert space
Hamiltonian          — sum of terms, each declared over a set of cells
```

## Using as a submodule in another project

```bash
git submodule add https://github.com/jpintobarros/lattice-hamiltonians.git deps/lattice-hamiltonians
pip install -e deps/lattice-hamiltonians
```

## Development

```bash
git clone ...
pip install -e ".[dev]"
pytest
```
