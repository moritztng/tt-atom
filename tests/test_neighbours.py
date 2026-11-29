"""tt_atom.neighbours.neighbour_list returns exactly ase's pairs (CPU)."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list

from tt_atom.neighbours import neighbour_list


def _si():
    a = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
    a.rattle(0.05, seed=0)
    return a


def _small_triclinic():            # heights below the cutoff: several images of the same atom are neighbours
    a = bulk("Cu", "fcc", a=3.6).repeat((2, 1, 1))
    a.rattle(0.05, seed=1)
    return a


def _outside():                    # atoms that have left the cell, as in MD without wrapping
    a = _si()
    a.positions += np.random.default_rng(2).integers(-2, 3, (len(a), 3)) @ a.cell.array
    return a


def _slab():
    a = _si()
    a.pbc = (True, True, False)
    return a


def _molecule():
    return Atoms("H8", positions=np.random.default_rng(3).uniform(0, 4, (8, 3)))


def _sheared():
    a = _si()
    a.set_cell(a.cell.array + np.array([[0, 0, 0], [4.0, 0, 0], [3.0, 5.0, 0]]), scale_atoms=True)
    return a


@pytest.mark.parametrize("make", [_si, _small_triclinic, _outside, _slab, _molecule, _sheared])
@pytest.mark.parametrize("cutoff", [5.0, 5.5])
def test_same_pairs_as_ase(make, cutoff):
    a = make()
    rows = lambda i, j, s: sorted(map(tuple, np.column_stack([i, j, s]).tolist()))
    ours, ref = neighbour_list(a, cutoff), neighbor_list("ijS", a, cutoff)
    assert len(ref[0]) > 0 and rows(*ours) == rows(*ref)
    assert (np.diff(ours[0]) >= 0).all()
