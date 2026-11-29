"""TensorNet energy and forces from an ase.Atoms without matgl at run time. The host builds the neighbour list and the
per-edge geometry in float64 and closes the reverse pass to the positions in closed form; the network between them runs on whatever
backend `run` wraps (the float64 reference here, a card through tt_ops)."""
import numpy as np
import torch

from . import embed as E
from . import layer as L
from . import model as M
from ..neighbours import neighbour_list


class Neighbours:
    """Full neighbour list of an ase.Atoms, both ends of every pair: edge_index [2, E] and each edge's periodic
    shift [E, 3] in A. The list is built out to cutoff + skin and kept until an atom has moved skin / 2 from where it
    was built (or the cell changes); each call returns the pairs inside the cutoff, so the result is the exact list."""

    def __init__(self, skin=0.0):
        self.skin, self.key, self.keep, self.out = skin, None, None, None

    def __call__(self, atoms, cutoff):
        """(edge_index, shifts, memo). The memo dict lives as long as this exact set of pairs does, so what a caller
        derives from the pairs alone (the slot layout) is built once per change of the pairs, not once per step or rebuild."""
        pos, key = atoms.positions, (len(atoms), atoms.cell.array.tobytes(), atoms.pbc.tobytes(), cutoff)
        built = key != self.key or ((pos - self.pos) ** 2).sum(1).max() > (self.skin / 2) ** 2
        if built:
            i, j, s = neighbour_list(atoms, cutoff + self.skin)
            self.key, self.pos, self.list = key, pos.copy(), (i, j, s @ atoms.cell.array)
        i, j, off = self.list
        keep = ((pos[j] + off - pos[i]) ** 2).sum(1) < cutoff ** 2
        if built or not np.array_equal(keep, self.keep):
            self.keep, old = keep, self.out
            ei, off = torch.from_numpy(np.stack([i[keep], j[keep]])).long(), torch.from_numpy(off[keep]).double()
            # the list comes sorted, so a rebuild that finds the same pairs returns the same arrays and the memo stands
            if old is None or old[0].shape != ei.shape or not (torch.equal(old[0], ei) and torch.equal(old[1], off)):
                self.out = ei, off, {}
        return self.out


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
    n, (ei, off, memo) = -(-len(atoms) // 32) * 32, (neighbours or Neighbours())(atoms, cutoff)   # whole tiles of rows; a pad atom has no edge
    layout = (n, min_width, own, atoms.numbers.tobytes())
    if layout not in memo:
        edge, send, table, d = L.slots(ei, n, min_width=min_width, own=own)
        real = edge < ei.shape[1]
        edge = edge.clamp(max=ei.shape[1] - 1)              # a pad slot repeats the last edge with a zero cutoff
        slot_ei = ei[:, edge]
        memo[layout] = slot_ei, off[edge], real[:, None].double(), code(slot_ei), send, table, d
    ei, off, mask, codes, send, table, d = memo[layout]
    pos = torch.from_numpy(atoms.positions)
    vec = pos[ei[1]] + off - pos[ei[0]]                     # slot order, [S, 3]
    r = vec.norm(dim=1)
    v = vec / r[:, None]
    trig = E._trig(r, cutoff)
    (rbf, drbf), (cut, dcut) = E.radial(r, cutoff, max_n, trig), E.cosine_cutoff(r, cutoff, trig)
    en, grbf, gcut, ggeo = run(codes, mask * rbf, mask * cut, mask * E.geometry(v), send, table, n, d)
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
            "scale": float(pot.data_std), "mean": float(pot.data_mean), "refs": pot.element_refs.property_offset.detach().double(), "own": own, "layout": LAYOUT}


LAYOUT = 2   # of the exported weights; a bundle saved under another layout is refused instead of misread


def load(bundle):
    """A bundle from `export`, or the path of one saved with torch.save."""
    bundle = bundle if isinstance(bundle, dict) else torch.load(bundle, weights_only=True)
    if bundle.get("layout") != LAYOUT:
        raise ValueError(f"TensorNet bundle has weight layout {bundle.get('layout', 1)}, this tt-atom reads {LAYOUT}: export it again")
    return bundle


def evaluate(bundle, atoms, run=None, neighbours=None):
    """(energy in eV, forces in eV/A) of an ase.Atoms from an exported bundle; `run` defaults to the float64 backend."""
    z = torch.tensor([bundle["elements"].index(s) for s in atoms.get_chemical_symbols()])
    t = len(bundle["elements"])
    return energy_forces(run or torch_run(bundle["w"], bundle["pair"].flatten(0, 1), bundle["units"]), lambda ei: z[ei[0]] * t + z[ei[1]], atoms,
                         bundle["cutoff"], bundle["max_n"], scale=bundle["scale"], shift=bundle["mean"] + float(bundle["refs"][z].sum()),
                         own=bundle["own"], neighbours=neighbours)
