"""TensorNet energy and forces from an ase.Atoms without matgl at run time. The host builds the neighbour list and the
per-edge geometry in float64 and closes the reverse pass to the positions in closed form; the network between them runs on whatever
backend `run` wraps (the float64 reference here, a card through tt_ops)."""
import numpy as np
import torch
from ase.neighborlist import neighbor_list

from . import embed as E
from . import layer as L
from . import model as M


class Neighbours:
    """Full neighbour list of an ase.Atoms, both ends of every pair: edge_index [2, E] and each edge's periodic
    shift [E, 3] in A. The list is built out to cutoff + skin and kept until an atom has moved skin / 2 from where it
    was built (or the cell changes); each call returns the pairs inside the cutoff, so the result is the exact list."""

    def __init__(self, skin=0.0):
        self.skin, self.key = skin, None

    def __call__(self, atoms, cutoff):
        pos, key = atoms.positions, (len(atoms), atoms.cell.array.tobytes(), atoms.pbc.tobytes(), cutoff)
        if key != self.key or ((pos - self.pos) ** 2).sum(1).max() > (self.skin / 2) ** 2:
            i, j, s = neighbor_list("ijS", atoms, cutoff + self.skin)
            self.key, self.pos, self.list = key, pos.copy(), (i, j, s @ atoms.cell.array)
        i, j, off = self.list
        keep = ((pos[j] + off - pos[i]) ** 2).sum(1) < cutoff ** 2
        return torch.from_numpy(np.stack([i[keep], j[keep]])).long(), torch.from_numpy(off[keep]).double()


def torch_run(w, pair, units, dtype=torch.float64):
    """The network on the float64 reference backend: slot inputs -> (atomic energies [N], edge gradients). `pair`
    [P, U] is the species part of an edge's message for every pair of species; a slot names its row."""
    def run(code, rbf, cut, geo, send, table, n, d):
        eye = torch.eye(3, dtype=dtype).reshape(3, 3, 1, 1).expand(3, 3, n, units)
        en, tape = M.forward(L.TorchOps, w, pair[code], (rbf, cut), list(geo.split(1, -1)), send, n, eye)
        grbf, gcut, ggeo = M.backward(L.TorchOps, w, tape, torch.ones_like(en), table, n, d, eye)
        return en.reshape(-1), sum(grbf), sum(gcut), ggeo
    return run


def energy_forces(run, code, atoms, cutoff, max_n, scale=1.0, shift=0.0, min_width=32, own=False, neighbours=None):
    """(energy in eV, forces [N, 3] in eV/A). `code(edge_index)` is each edge's row [E] in the run's species-pair table;
    scale and shift are the model's energy normalisation, shift already summed over the atoms. `neighbours` is a
    Neighbours to keep between calls; without one the list is built afresh."""
    n, (ei, off) = -(-len(atoms) // 32) * 32, (neighbours or Neighbours())(atoms, cutoff)   # whole tiles of rows; a pad atom has no edge
    edge, send, table, d = L.slots(ei, n, min_width=min_width, own=own)
    real = edge < ei.shape[1]
    edge = edge.clamp(max=ei.shape[1] - 1)                  # a pad slot repeats the last edge with a zero cutoff
    ei, mask = ei[:, edge], real[:, None].double()
    vec = torch.from_numpy(atoms.positions)[ei[1]] + off[edge] - torch.from_numpy(atoms.positions)[ei[0]]   # slot order, [S, 3]
    r = vec.norm(dim=1)
    v = vec / r[:, None]
    (rbf, drbf), (cut, dcut) = E.radial(r, cutoff, max_n), E.cosine_cutoff(r, cutoff)
    en, grbf, gcut, ggeo = run(code(ei), mask * rbf, mask * cut, mask * E.geometry(v), send, table, n, d)
    gvec = mask * (((drbf * grbf.double()).sum(1, keepdim=True) + dcut * gcut.double()) * v + E.geometry_grad(v, ggeo.double()) / r[:, None])
    grad = torch.zeros(len(atoms), 3, dtype=torch.float64).index_add_(0, ei[1], gvec).index_add_(0, ei[0], -gvec)
    return scale * float(en.double()[:len(atoms)].sum()) + shift, -(scale * grad).numpy()


def export(pot, own=False):
    """Everything a run needs from a matgl potential as plain tensors and numbers, so torch.save keeps it and
    `evaluate` runs without matgl. own=True for weights trained before matgl 3 (see layer.slots)."""
    m = pot.model
    t = torch.arange(len(m.element_types))
    grid = torch.stack(torch.meshgrid(t, t, indexing="ij")).reshape(2, -1)
    return {"w": M.weights(m, torch.float64), "pair": E.pair(m.tensor_embedding, t, grid).reshape(len(t), len(t), -1),
            "elements": list(m.element_types), "cutoff": float(m.cutoff), "max_n": int(m.bond_expansion.max_n), "units": int(m.units),
            "scale": float(pot.data_std), "mean": float(pot.data_mean), "refs": pot.element_refs.property_offset.detach().double(), "own": own}


def evaluate(bundle, atoms, run=None, neighbours=None):
    """(energy in eV, forces in eV/A) of an ase.Atoms from an exported bundle; `run` defaults to the float64 backend."""
    z = torch.tensor([bundle["elements"].index(s) for s in atoms.get_chemical_symbols()])
    t = len(bundle["elements"])
    return energy_forces(run or torch_run(bundle["w"], bundle["pair"].flatten(0, 1), bundle["units"]), lambda ei: z[ei[0]] * t + z[ei[1]], atoms,
                         bundle["cutoff"], bundle["max_n"], scale=bundle["scale"], shift=bundle["mean"] + float(bundle["refs"][z].sum()),
                         own=bundle["own"], neighbours=neighbours)
