# TensorNet

TT-Atom runs the TensorNet-MatPES potential, energy and forces, on one Blackhole chip. It matches
matgl in float64 to about 1 meV/atom and 2 meV/A, and runs 4096 atoms at about 11.8k atoms/s
under molecular dynamics. There is no GPU comparison for this model yet, so there is no
per-dollar claim.

## Supported weights

| weights | license | energy | forces | stress |
|---|---|---|---|---|
| `TensorNet-MatPES-PBE-v2025.1-PES` | BSD-3 (matgl) | yes | analytic `-dE/dpos` | no |

Bring your own copy: the files live in the [matgl](https://github.com/materialsvirtuallab/matgl)
repository at tag `v1.3.0` under `pretrained_models/`. The newer 2025.2 weights on Hugging Face
carry no stated license, so they are not listed here.

## Use it

Export the weights once, in an environment that has matgl 1.3 (CPU is enough):

```bash
python tools/export_tensornet_weights.py TensorNet-MatPES-PBE-v2025.1-PES tensornet.pt --own
```

The result is a plain tensor file. Running it needs neither matgl nor DGL:

```python
from ase.build import bulk
from tt_atom import TensorNetCalculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (6, 6, 6)
atoms.calc = TensorNetCalculator("tensornet.pt")
print(atoms.get_potential_energy(), atoms.get_forces())
atoms.calc.close()
```

The calculator keeps its neighbour list with a 0.5 A skin and rebuilds it only when an atom has
moved a quarter of an angstrom, so the list is exact on every call. The first call at a new
system size compiles for a few seconds.

## Accuracy

Graded against matgl 1.3 in float64 on diamond Si with every atom displaced by a Gaussian of
0.01 A and of 0.1 A. Bars: the energy error may not differ by more than 1 meV/atom between the
two displacements, force MAE at most 3 meV/A at 0.01 A and at most 1 % of the mean force at 0.1 A.

| atoms | energy error (0.01 A / 0.1 A) | force MAE (0.01 A / 0.1 A) | mean force at 0.1 A |
|---:|---:|---:|---:|
| 216 | +1.20 / +1.05 meV/atom | 1.64 / 2.05 meV/A | 1.37 eV/A |
| 1000 | +0.97 / +0.91 meV/atom | 1.58 / 1.99 meV/A | 1.50 eV/A |
| 4096 | +0.83 / +0.89 meV/atom | 1.59 / 1.98 meV/A | 1.51 eV/A |

The energy error is a near-constant offset, which is why the bar is on its spread. The node
features and every linear layer run in float32; only the per-edge tensors are bfloat16. Passing
`edge_dtype=None` keeps the edges in float32 too, which brings the force MAE to 0.2 to 0.5 meV/A
and costs speed. An all-bfloat16 layer fails the bars (energy error moves 6.7 meV/atom between
the two displacements) and is not offered.

## Throughput

One chip (p150, AICLK 1350 MHz, minimum 1325, sampled during every run), periodic Si, energy and
forces. The protocol is molecular dynamics, not a frozen structure: velocity Verlet at 1 fs,
velocities drawn at 600 K (the run settles near 300 K), 100 warm-up steps and then the mean over
300 steps, list rebuilds included.

| atoms | step (mean) | of which on the card | list rebuilds in 300 steps | atoms/s |
|---:|---:|---:|---:|---:|
| 216 | 30.0 ms | 25.4 ms | 11 | 7.2k |
| 1000 | 91.0 ms | 75.7 ms | 13 | 11.0k |
| 4096 | 347.6 ms | 287 to 299 ms | 14 | 11.8k |

The 4096 row is the mean of five runs (336.4, 341.4, 348.3, 356.0 and 355.8 ms); the host was shared with
other jobs (load average up to 20 on 64 cores), which moves a run by about 10 ms. A crystal near
300 K rebuilds its list every 20 steps or so. A liquid rebuilds more often and each rebuild costs
60 to 80 ms at 4096 atoms, so expect a lower rate there.

## Architecture

The model has two interaction layers of 128 units with O(3) equivariance, a 5 A cutoff, three
radial basis functions and SiLU activations. Each node carries a scalar, a vector and a symmetric
traceless tensor per unit.

- **Host:** neighbour list, edge vectors and radial basis in float64, and the chain rule from the
  network's edge gradients back to forces, in closed form.
- **Card:** the embedding, both interaction layers, the readout and the whole reverse pass.
  There is no autograd on the card: each layer has a hand-written backward
  (`tt_atom/tensornet/layer.py`), written once over a small ops interface with a float64 torch
  backend (the reference, tested against matgl to 1e-9) and a ttnn backend
  (`tt_atom/tensornet/tt_ops.py`).
- **Layout:** edges sit in padded per-receiver slots, so a sum over neighbours is a sum over one
  tensor axis and needs no scatter. Node tensors are stored as 9 independent components per unit
  in an orthogonal basis. The step is captured once per system size and replayed as a trace.

A float32 matmul on the card loses bits when it accumulates across more than 32 inner-dimension
elements, which showed up as a 3.5 meV/atom energy offset. The linear layers therefore run in
blocks of 32 rows whose results are added, and neighbour sums are explicit add trees.

## Reproduce

Host tests against matgl in float64 (needs a matgl environment):

```bash
python -m pytest tests/test_tensornet_layer.py
```

Accuracy of the calculator on a chip, then the benchmark:

```bash
TT_VISIBLE_DEVICES=0 PYTHONPATH=. python benchmarks/tensornet_calc_check.py tensornet.pt 6
TT_VISIBLE_DEVICES=0 PYTHONPATH=.:benchmarks python benchmarks/bench_tensornet_tt.py tensornet.pt \
  --out bench.json --sizes 216,1000,4096 --md 300 --steps 300 --warmup 100
```
