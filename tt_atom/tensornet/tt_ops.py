"""The ops of tt_atom.tensornet.layer on one chip with stock ttnn ops. Node tensors [3, 3, N, U], edge tensors
[S, W], all tile layout. Component mixing is done with slices and concats over whole [N, U] planes, so nothing
smaller than a tile ever sits in the tile plane."""
import torch

from .. import device as D
from .. import scatter as SC
from .layer import Q2


class TtOps:
    def __init__(self, dev, n, d, units, dtype=None, ttnn=None):
        if ttnn is None:
            import ttnn

        self.tt, self.dev, self.n, self.d, self.u = ttnn, dev, n, d, units
        self.dtype = dtype or ttnn.bfloat16
        self.cfg = D.compute_kernel_config() if ttnn.__name__ == "ttnn" else None
        self.add, self.sub, self.mul = ttnn.add, ttnn.subtract, ttnn.multiply
        self.silu, self.recip, self.rsqrt, self.sigmoid = ttnn.silu, ttnn.reciprocal, ttnn.rsqrt, ttnn.sigmoid
        self._zero = self.up(torch.zeros(1, 1, n, units))

    def index(self, idx):
        return self.tt.from_torch(idx.to(torch.int32), dtype=self.tt.uint32, layout=self.tt.ROW_MAJOR_LAYOUT, device=self.dev)

    def up(self, t):
        return self.tt.from_torch(t.float().contiguous(), dtype=self.dtype, layout=self.tt.TILE_LAYOUT, device=self.dev)

    def weight(self, t, block=True):
        """A matmul operand. At float32 it goes up in pieces that `linear` multiplies one by one and adds, because only
        the card's float32 multiplies and adds are exact: a matmul's accumulation over more than one tile of the inner
        dimension truncates (1e-4, one sign, an energy offset), see benchmarks/probe_mm_bits.py. A matrix with a few
        input rows (the radial projections, which feed neighbour sums that cancel ~100x on a lattice) goes up row by
        row; a wide one in 32-row blocks when `block` is True (forward energy path), or one split-bf16 matmul when
        `block` is False (backward force path, where 1e-4 rel is ~0.1 meV/A)."""
        if not self.cfg or self.dtype != self.tt.float32:
            return self.up(t)
        k = t.shape[-2]
        if block and k <= 8 and t.dim() == 2:
            return [self.up(row[None]) for row in t]
        if not block:
            return SC.const(t.float(), self.dev, self.dtype)
        step = 32 if k % 32 == 0 else k
        return [SC.const(t[..., i:i + step, :].float(), self.dev, self.dtype) for i in range(0, k, step)]

    def full(self, row, s):
        """A [1, W] constant written out as [s, W], once per graph shape. A float32 multiply or add with a [1, W] operand
        runs 3x slower on the card than with a full or a [s, 1] one (benchmarks/probe_eltwise.py); 1 * w is exact."""
        return self.tt.multiply(self.up(torch.ones(s, 1)), row)

    def cast(self, x):
        return x if x.dtype == self.dtype else self.tt.typecast(x, self.dtype)

    def cat(self, xs):
        return self.tt.concat(xs, dim=-1)

    def split(self, x, k):
        shape, w = list(x.shape), x.shape[-1] // k
        return [self.tt.slice(x, [0] * (len(shape) - 1) + [c * w], shape[:-1] + [(c + 1) * w]) for c in range(k)]

    def usum(self, x):
        return self.tt.sum(x, dim=-1, keepdim=True)

    def scale(self, x, s):
        return self.tt.multiply(x, float(s))

    def silu_t(self, g, x, y):                     # sigmoid rides in the multiply at float32 only: folded at bf16 it biases the forces
        tt, op = self.tt, self.tt.UnaryOpType
        d = tt.add(tt.subtract(x, y), 1.0)
        if x.dtype == tt.float32:
            return tt.multiply(x, tt.multiply(g, d), input_tensor_a_activations=[tt.UnaryWithParam(op.SIGMOID)])
        return tt.multiply(g, tt.multiply(tt.sigmoid(x), d))

    def linear(self, x, w, b=None):
        if isinstance(w, list):
            y = self._sum([SC.mm(c, p, self.cfg, self.tt) if isinstance(p, tuple) else self.tt.multiply(c, p)
                           for c, p in zip(self.split(x, len(w)), w)])
        else:
            y = SC.mm(x, w, self.cfg, self.tt)
        return y if b is None else self.tt.add(y, b)

    def comp(self, x, i, j):                       # [3, 3, N, U] -> component (i, j) as [1, 1, N, U]
        return self.tt.slice(x, [i, j, 0, 0], [i + 1, j + 1, self.n, self.u])

    def stack(self, planes):                       # nine [1, 1, N, U], row-major over (i, j) -> [3, 3, N, U]
        return self.tt.concat([self.tt.concat(planes[3 * i:3 * i + 3], dim=1) for i in range(3)], dim=0)

    def t(self, x):
        return self.tt.permute(x, (1, 0, 2, 3))

    def csum(self, x):
        tt, n, u = self.tt, self.n, self.u
        r = [tt.slice(x, [i, 0, 0, 0], [i + 1, 3, n, u]) for i in range(3)]
        row = tt.add(tt.add(r[0], r[1]), r[2])
        c = [tt.slice(row, [0, j, 0, 0], [1, j + 1, n, u]) for j in range(3)]
        return tt.add(tt.add(c[0], c[1]), c[2])

    def mat(self, a, b):
        tt, n, u = self.tt, self.n, self.u
        ac = [tt.slice(a, [0, j, 0, 0], [3, j + 1, n, u]) for j in range(3)]
        br = [tt.slice(b, [j, 0, 0, 0], [j + 1, 3, n, u]) for j in range(3)]
        return tt.add(tt.add(tt.multiply(ac[0], br[0]), tt.multiply(ac[1], br[1])), tt.multiply(ac[2], br[2]))

    def rows(self, parts):
        flat = [self.tt.reshape(self.comp(p, i, j), (self.n, self.u)) for p in parts for i in range(3) for j in range(3)]
        return self.tt.concat(flat, dim=1)

    def unrows(self, r, k):
        u, n = self.u, self.n
        plane = lambda c: self.tt.reshape(self.tt.slice(r, [0, c * u], [n, (c + 1) * u]), (1, 1, n, u))
        return [self.stack([plane(9 * p + c) for c in range(9)]) for p in range(k)]

    def gather(self, idx, r):
        tt = self.tt
        return tt.to_layout(SC.embed_rows(tt, idx, tt.to_layout(r, tt.ROW_MAJOR_LAYOUT)), tt.TILE_LAYOUT)

    def _cols(self, x, k, width):
        return [self.tt.slice(x, [0, c * width], [x.shape[0], (c + 1) * width]) for c in range(k)]

    def _sum(self, xs):
        out = xs[0]
        for x in xs[1:]:
            out = self.tt.add(out, x)
        return out

    def linear9(self, c, ws):
        """One matmul per part: the part's component columns stacked as rows."""
        tt, n, u = self.tt, self.n, self.u
        out = [self.linear(c[0], ws[0])]
        for lo, k, w in ((1, 3, ws[1]), (4, 5, ws[2])):
            y = self.linear(tt.concat(c[lo:lo + k], dim=0), w)
            out += [tt.slice(y, [i * n, 0], [(i + 1) * n, u]) for i in range(k)]
        return out

    def unpack9_msg(self, c):
        tt, n, u = self.tt, self.n, self.u
        i0, a01, a02, a12, q1, q2, s01, s02, s12 = [tt.reshape(t, (1, 1, n, u)) for t in c]
        t = tt.multiply(q2, Q2)
        b = tt.add(i0, t)
        return self.stack([
            tt.add(b, q1), tt.add(a01, s01), tt.add(a02, s02),
            tt.subtract(s01, a01), tt.subtract(b, q1), tt.add(a12, s12),
            tt.subtract(s02, a02), tt.subtract(s12, a12), tt.subtract(i0, tt.add(t, t)),
        ])

    def pack9_msg(self, g):
        tt, n, u = self.tt, self.n, self.u
        c = lambda r, k: tt.reshape(self.comp(g, r, k), (n, u))
        g00, g01, g02 = c(0, 0), c(0, 1), c(0, 2)
        g10, g11, g12 = c(1, 0), c(1, 1), c(1, 2)
        g20, g21, g22 = c(2, 0), c(2, 1), c(2, 2)
        s = tt.add(g00, g11)
        return [
            tt.add(s, g22),
            tt.subtract(g01, g10), tt.subtract(g02, g20), tt.subtract(g12, g21),
            tt.subtract(g00, g11), tt.multiply(tt.subtract(s, tt.add(g22, g22)), Q2),
            tt.add(g01, g10), tt.add(g02, g20), tt.add(g12, g21),
        ]

    def unpack9_embed(self, c):
        tt, n, u, z = self.tt, self.n, self.u, self._zero
        i0, a01, a02, a12, s00, s11, s01, s02, s12 = [tt.reshape(t, (1, 1, n, u)) for t in c]
        return [
            self.stack([i0, z, z, z, i0, z, z, z, i0]),
            self.stack([z, a01, a02, tt.neg(a01), z, a12, tt.neg(a02), tt.neg(a12), z]),
            self.stack([s00, s01, s02, s01, s11, s12, s02, s12, tt.neg(tt.add(s00, s11))]),
        ]

    def pack9_embed(self, parts):
        tt, n, u = self.tt, self.n, self.u
        gi, ga, gs = parts
        c = lambda p, r, k: tt.reshape(self.comp(p, r, k), (n, u))
        return [
            tt.add(tt.add(c(gi, 0, 0), c(gi, 1, 1)), c(gi, 2, 2)),
            tt.subtract(c(ga, 0, 1), c(ga, 1, 0)), tt.subtract(c(ga, 0, 2), c(ga, 2, 0)), tt.subtract(c(ga, 1, 2), c(ga, 2, 1)),
            tt.subtract(c(gs, 0, 0), c(gs, 2, 2)), tt.subtract(c(gs, 1, 1), c(gs, 2, 2)),
            tt.add(c(gs, 0, 1), c(gs, 1, 0)), tt.add(c(gs, 0, 2), c(gs, 2, 0)), tt.add(c(gs, 1, 2), c(gs, 2, 1)),
        ]

    def expand(self, f):
        f0, f1, f2 = self._cols(f, 3, self.u)
        return self.tt.concat([f0, f1, f1, f1, f2, f2, f2, f2, f2], dim=1)

    def fold9(self, x):
        c = self._cols(x, 9, self.u)
        return self.tt.concat([c[0], self._sum(c[1:4]), self._sum(c[4:9])], dim=1)

    def slot_sum(self, x, n):
        """Sum of each node's slots: the D row blocks of N added in float32 via a binary tree. On a near-symmetric
        lattice the vector and tensor parts cancel ~100x over the neighbours; float32 adds are exact to rounding."""
        tt, w, cur = self.tt, x.shape[-1], self.d
        y = x if x.dtype == tt.float32 else tt.typecast(x, tt.float32)
        rem = None
        while cur > 1:
            half = cur // 2
            if cur % 2:
                tail = tt.slice(y, [(cur - 1) * n, 0], [cur * n, w])
                rem = tail if rem is None else tt.add(rem, tail)
            a = tt.slice(y, [0, 0], [half * n, w])
            b = tt.slice(y, [half * n, 0], [2 * half * n, w])
            y = tt.add(a, b)
            cur = half
        if rem is not None:
            y = tt.add(y, rem)
        return self.cast(y)

    def mul_slots(self, x, m, d):
        """The D slot blocks as a dim the node rows broadcast over: no [S, W] copy of them is written."""
        tt, (n, w) = self.tt, m.shape
        return tt.reshape(tt.multiply(tt.reshape(x, (1, d, n, x.shape[-1])), tt.reshape(m, (1, 1, n, w))), (d * n, w))

    def mul_wide(self, a, b):
        """slot_sum adds in float32, so the product is written there: nothing is rounded to bfloat16 and cast back."""
        return self.tt.multiply(a, b, dtype=self.tt.float32)

    def scatter(self, x, table, n):
        width = x.shape[-1]
        out = SC.segment_sum(self.tt, x, table, table.shape[-1] // n, n, width)
        return self.tt.to_layout(self.tt.reshape(out, (n, width)), self.tt.TILE_LAYOUT)


def to_device(o, w, oe=None):
    """Weights from layer.weights -> device tensors (biases as [1, out])."""
    oe = oe or o
    node = lambda m: o.weight(m, block=False)
    return {"edge": [(oe.weight(wt), oe.up(b[None])) for wt, b in w["edge"]],
            "edge_t": [oe.weight(m, block=False) for m in w["edge_t"]],
            "node": [node(m) for m in w["node"]], "node_t": [node(m) for m in w["node_t"]]}


def model_to_device(o, ol, w, oe=None):
    """Weights from model.weights -> device tensors: embedding and readout through `o`, layers through `ol`,
    and layer edge MLPs through `oe` (defaults to `ol`). Only the k=3 radial projections stay row-by-row;
    wide linears use one split-bf16 matmul (D67: constant offset, diff <= 1 meV/atom, 4x fewer matmuls)."""
    m4 = lambda m: o.weight(m[None, None], block=False)
    b4, t, t_b = (lambda b: o.up(b[None, None, None])), o.weight, (lambda m: o.weight(m, block=False))
    e, r = w["embed"], w["readout"]
    chain = lambda ws: [(m4(wt), b4(b)) for wt, b in ws]
    return {"embed": {"proj": [(t(wt), o.up(b[None])) for wt, b in e["proj"]], "proj_t": [t_b(m) for m in e["proj_t"]],
                      "scalar": chain(e["scalar"]), "scalar_t": [m4(m) for m in e["scalar_t"]],
                      "node": [m4(m) for m in e["node"]], "node_t": [m4(m) for m in e["node_t"]], "ln": tuple(b4(v) for v in e["ln"])},
            "layers": [to_device(ol, wl, oe=oe) for wl in w["layers"]],
            "readout": {"ln": tuple(b4(v) for v in r["ln"]), "value": chain(r["value"]), "gate": chain(r["gate"]),
                        "value_t": [m4(m) for m in r["value_t"]], "gate_t": [m4(m) for m in r["gate_t"]]}}


def runner(dev, w, pair, units, layer_dtype=None, edge_dtype=None, ttnn=None, trace=True):
    """The network on one chip as potential.energy_forces's `run`: embedding and readout float32, the interaction
    layers at `layer_dtype` (float32 unless given), and optional `edge_dtype` for the [S, 9 U] edge traffic.
    Weights and the species-pair table `pair` [P, U] go up once, a slot's pair row is gathered on the card; the ops of a graph shape (N, D) are kept.
    When `trace` is True, each (N, D, len(table)) shape is captured once and replayed with in-place input copies."""
    if ttnn is None:
        import ttnn
    from . import model as M
    from ..trace import _host_like

    shapes, wd, traces = {}, [], {}
    down = lambda t: ttnn.to_torch(t).double()

    def _step(o, ol, oe, eye, eye_l, ones, wts, code_d, edge_d, send_d, table_d, n, d):
        s, r = edge_d.shape[0], edge_d.shape[1] - 9
        edge = ttnn.slice(edge_d, [0, 0], [s, r]), ttnn.slice(edge_d, [0, r], [s, r + 1])
        geo = [ttnn.slice(edge_d, [0, c], [s, c + 1]) for c in range(r + 1, r + 9)]
        edge_l = edge if ol is o else (ol.cast(edge[0]), ol.cast(edge[1]))
        e, tape = M.forward(o, wts, o.gather(code_d, wd[1]), edge, geo, send_d, n, eye,
                            ol=ol, edge_l=edge_l, eye_l=eye_l, oe=oe)
        grbf, gcut, ggeo = M.backward(o, wts, tape, ones, table_d, n, d, eye, ol=ol, eye_l=eye_l, oe=oe)
        # the three edge gradients come down as one [S, R + 9] tensor, for the reason the inputs go up as one
        return e, ttnn.concat([o._sum([o.cast(g) for g in grbf]), o._sum([o.cast(g) for g in gcut]), ggeo], dim=-1)

    def run(code, rbf, cut, geo, send, table, n, d):
        key = (n, d, int(table.shape[0]))
        if trace and ttnn.__name__ == "ttnn" and key not in traces and traces:
            # ttnn 0.68.0 corrupts buffers when two traces coexist on a device (even allocating new shape
            # buffers while a trace is live warns) and hangs if disable_and_clear_program_cache() runs
            # while a trace is live. Release before allocating the next shape or clearing the cache.
            ttnn.synchronize_device(dev)
            for old_tid, _, _ in traces.values():
                ttnn.release_trace(dev, old_tid)
            traces.clear()
        if (n, d) not in shapes:
            o = TtOps(dev, n, d, units, dtype=ttnn.float32, ttnn=ttnn)
            ol = o if layer_dtype in (None, ttnn.float32) else TtOps(dev, n, d, units, dtype=layer_dtype, ttnn=ttnn)
            oe = ol if edge_dtype in (None, ol.dtype) else TtOps(dev, n, d, units, dtype=edge_dtype, ttnn=ttnn)
            eye = torch.eye(3).reshape(3, 3, 1, 1).expand(3, 3, n, units)
            wd or wd.extend([model_to_device(o, ol, w, oe=oe), o.up(pair)])
            # the embedding's row-form radial projections read their weight rows and bias at full [S, U] shape
            proj = [([o.full(r, n * d) for r in wt], o.full(b, n * d)) if isinstance(wt, list) else (wt, b)
                    for wt, b in wd[0]["embed"]["proj"]]
            shapes[n, d] = (o, ol, oe, o.up(eye), ol.up(eye), o.up(torch.ones(1, 1, n, 1)),
                            {**wd[0], "embed": {**wd[0]["embed"], "proj": proj}})
        o, ol, oe, eye, eye_l, ones, wts = shapes[n, d]
        # radial basis, cutoff and the 8 geometry scalars go up as one [S, R + 9] tensor and are cut into columns on
        # the card: every upload is padded to a full tile of columns, so three of them move 3x the data
        edge = torch.cat([rbf, cut, geo], 1).float().contiguous()
        if not trace or ttnn.__name__ != "ttnn":
            e, grad = _step(o, ol, oe, eye, eye_l, ones, wts, o.index(code), o.up(edge), o.index(send), o.index(table), n, d)
        else:
            hosts = [code.to(torch.int32).contiguous(), edge, send.to(torch.int32).contiguous(), table.to(torch.int32).contiguous()]
            if key not in traces:
                D.program_cache_for(dev, ("tensornet_trace", n, d, int(table.shape[0])))
                ins = [o.index(code), o.up(edge), o.index(send), o.index(table)]
                _step(o, ol, oe, eye, eye_l, ones, wts, *ins, n, d)
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                outs = _step(o, ol, oe, eye, eye_l, ones, wts, *ins, n, d)
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
                traces[key] = (tid, ins, outs)
            else:
                for dst, src in zip(traces[key][1], hosts):
                    ttnn.copy_host_to_device_tensor(_host_like(ttnn, dst, src), dst)
            ttnn.execute_trace(dev, traces[key][0], cq_id=0, blocking=True)
            e, grad = traces[key][2]
        r = rbf.shape[1]
        grad = down(grad)
        return down(e).reshape(-1), grad[:, :r], grad[:, r:r + 1], grad[:, r + 1:]
    return run
