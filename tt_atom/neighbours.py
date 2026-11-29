"""Full periodic neighbour list of an ase.Atoms from a k-d tree over the atoms and their images near the cell."""
import itertools

import numpy as np
from scipy.spatial import cKDTree


def neighbour_list(atoms, cutoff):
    """(i, j, S): every ordered pair with |pos[j] + S @ cell - pos[i]| < cutoff, S the integer cell shifts [E, 3],
    sorted by i then j. The same pairs as ase.neighborlist.neighbor_list("ijS", atoms, cutoff), for any cell, any
    pbc and atoms outside the cell, about 20x faster at a few thousand atoms."""
    pos, pbc, n = atoms.positions, np.asarray(atoms.pbc, bool), len(atoms)
    cell = atoms.cell.complete().array                           # a missing vector (no pbc there) is filled in
    inv = np.linalg.inv(cell)
    frac = pos @ inv
    wrap = np.where(pbc, np.floor(frac), 0.0)
    frac, home = frac - wrap, pos - wrap @ cell                  # the image of each atom inside the cell
    margin = np.where(pbc, cutoff * np.linalg.norm(inv, axis=0), np.inf)   # cutoff over the cell's height
    reach = [range(-m, m + 1) for m in np.ceil(np.where(pbc, margin, 0)).astype(int)]
    pts, idx, shift = [home], [np.arange(n)], [np.zeros((n, 3))]
    for s in itertools.product(*reach):                          # images within the cutoff of the cell
        if any(s):
            f = frac + s
            k = np.nonzero(((f > -margin) & (f < 1 + margin)).all(1))[0]
            pts.append(home[k] + np.array(s) @ cell), idx.append(k), shift.append(np.broadcast_to(np.array(s, float), (len(k), 3)))
    idx, shift = np.concatenate(idx), np.concatenate(shift)
    p, q = cKDTree(np.concatenate(pts)).query_pairs(cutoff, output_type="ndarray").T
    p, q = np.concatenate([p, q]), np.concatenate([q, p])       # both directions; the first end must be a real atom
    i, q = p[p < n], q[p < n]
    j = idx[q]
    s = shift[q] + wrap[i] - wrap[j]
    vec = pos[j] + s @ cell - pos[i]
    keep = (vec ** 2).sum(1) < cutoff ** 2                       # the tree's bound is <=, ase's is <
    order = np.lexsort((j[keep], i[keep]))
    return i[keep][order], j[keep][order], s[keep][order].astype(int)
