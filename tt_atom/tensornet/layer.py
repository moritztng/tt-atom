"""One TensorNet interaction layer, forward and reverse, written once over a small set of tensor ops.

Node tensors are held as [3, 3, N, U]: the 3x3 Cartesian components lead, so every op works on whole [N, U]
planes. Edges live in the receiver's padded slots, S = N * D rows, slot (i, k) the k-th edge into node i; pad
slots carry cutoff 0, which zeroes their message forward and their gradient in reverse.

`TorchOps` is the float64 reference of the ops; the device backend implements the same names with ttnn.
"""
import numpy as np
import torch

from ..scatter import build_gather

# A node tensor's compact [N, 9 U] form holds its coefficients in an orthogonal basis of the 3x3 matrices: the
# identity (squared norm 3), then e01 - e10, e02 - e20, e12 - e21, e00 - e11, Q2 (e00 + e11 - 2 e22), e01 + e10,
# e02 + e20, e12 + e21 (squared norm 2 each). 1 + 3 + 5 = scalar, skew, traceless. With one norm per part,
# projecting onto the basis is pack9_msg followed by a division that `weights` puts into the part's linear.
# Between pack, linear9 and unpack the compact form travels as its 9 columns [N, U]; it is concatenated only where
# one [N, 9 U] tensor is read (the slot gather and the slot products).
Q2 = 3 ** -0.5


class TorchOps:
    add, sub, mul = staticmethod(torch.add), staticmethod(torch.sub), staticmethod(torch.mul)
    silu = staticmethod(torch.nn.functional.silu)

    @staticmethod
    def scale(x, s):
        return x * s

    @staticmethod
    def recip(x):
        return 1.0 / x

    @staticmethod
    def silu_t(g, x, y):                           # reverse of y = silu(x), y kept from the forward pass
        return g * torch.sigmoid(x) * (1 + x - y)

    sigmoid = staticmethod(torch.sigmoid)

    @staticmethod
    def cast(x):                                   # to this backend's dtype
        return x

    @staticmethod
    def rsqrt(x):
        return x.rsqrt()

    @staticmethod
    def cat(xs):                                   # along the last dim
        return torch.cat(xs, -1)

    @staticmethod
    def split(x, k):                               # last dim into k equal blocks
        return list(x.chunk(k, -1))

    @staticmethod
    def usum(x):                                   # sum over the last dim, kept
        return x.sum(-1, keepdim=True)

    @staticmethod
    def linear(x, w, b=None):                      # w [in, out]
        y = x @ w
        return y if b is None else y + b

    @staticmethod
    def t(x):                                      # transpose of the 3x3 components
        return x.transpose(0, 1)

    @staticmethod
    def csum(x):                                   # sum over the 3x3 components, kept as [1, 1, N, U]
        return x.sum((0, 1), keepdim=True)

    @staticmethod
    def mat(a, b):                                 # 3x3 matrix product per node and unit
        return torch.einsum("ijnu,jknu->iknu", a, b)

    @staticmethod
    def rows(parts):                               # three [3, 3, N, U] -> [N, 27 U]
        return torch.cat([p.permute(2, 0, 1, 3).reshape(p.shape[2], -1) for p in parts], -1)

    @staticmethod
    def unrows(r, k):                              # [N, k 9 U] -> k tensors [3, 3, N, U]
        n = r.shape[0]
        return list(r.reshape(n, k, 3, 3, -1).permute(1, 2, 3, 0, 4))

    @staticmethod
    def linear9(c, ws):                            # 9 columns [N, U], compact 1+3+5, one weight per part
        return [c[0] @ ws[0], *(x @ ws[1] for x in c[1:4]), *(x @ ws[2] for x in c[4:])]

    @staticmethod
    def unpack9_msg(c):                            # 9 columns [N, U], coefficients in the basis above -> [3, 3, N, U]
        i0, a01, a02, a12, q1, q2, s01, s02, s12 = c
        t = q2 * Q2
        row0 = torch.stack([i0 + t + q1, a01 + s01, a02 + s02], 0)
        row1 = torch.stack([s01 - a01, i0 + t - q1, a12 + s12], 0)
        row2 = torch.stack([s02 - a02, s12 - a12, i0 - 2 * t], 0)
        return torch.stack([row0, row1, row2], 0)

    @staticmethod
    def pack9_msg(g):                              # [3, 3, N, U] -> 9 columns [N, U] (adjoint of unpack9_msg)
        return [
            g[0, 0] + g[1, 1] + g[2, 2],
            g[0, 1] - g[1, 0], g[0, 2] - g[2, 0], g[1, 2] - g[2, 1],
            g[0, 0] - g[1, 1], (g[0, 0] + g[1, 1] - 2 * g[2, 2]) * Q2,
            g[0, 1] + g[1, 0], g[0, 2] + g[2, 0], g[1, 2] + g[2, 1],
        ]

    @staticmethod
    def unpack9_embed(c):                          # 9 columns [N, U] -> three [3, 3, N, U] (I, A, S)
        i0, a01, a02, a12, s00, s11, s01, s02, s12 = c
        z = torch.zeros_like(i0)
        I = torch.stack([torch.stack([i0, z, z], 0), torch.stack([z, i0, z], 0), torch.stack([z, z, i0], 0)], 0)
        A = torch.stack([torch.stack([z, a01, a02], 0), torch.stack([-a01, z, a12], 0), torch.stack([-a02, -a12, z], 0)], 0)
        S = torch.stack([torch.stack([s00, s01, s02], 0), torch.stack([s01, s11, s12], 0), torch.stack([s02, s12, -s00 - s11], 0)], 0)
        return [I, A, S]

    @staticmethod
    def pack9_embed(parts):                        # three [3, 3, N, U] -> 9 columns [N, U] (adjoint of unpack9_embed)
        gi, ga, gs = parts
        return [
            gi[0, 0] + gi[1, 1] + gi[2, 2],
            ga[0, 1] - ga[1, 0], ga[0, 2] - ga[2, 0], ga[1, 2] - ga[2, 1],
            gs[0, 0] - gs[2, 2], gs[1, 1] - gs[2, 2],
            gs[0, 1] + gs[1, 0], gs[0, 2] + gs[2, 0], gs[1, 2] + gs[2, 1],
        ]

    @staticmethod
    def gather(idx, r):
        return r[idx]

    @staticmethod
    def expand(f):                                 # [S, 3 U] -> [S, 9 U], 1+3+5 copies
        f0, f1, f2 = f.chunk(3, -1)
        return torch.cat([f0, f1, f1, f1, f2, f2, f2, f2, f2], -1)

    @staticmethod
    def fold9(x):                                  # [S, 9 U] -> [S, 3 U], sum over 1+3+5 groups
        c = x.chunk(9, -1)
        return torch.cat([c[0], c[1] + c[2] + c[3], c[4] + c[5] + c[6] + c[7] + c[8]], -1)

    @staticmethod
    def slot_sum(x, n):                            # [D N, W] -> [N, W]
        return x.reshape(-1, n, x.shape[-1]).sum(0)

    @staticmethod
    def mul_slots(x, m, d):                        # [D N, W] times [N, W], the same node row in each of its D slots
        return x * m.repeat(d, 1)

    mul_wide = staticmethod(torch.mul)             # a product on its way into slot_sum

    @staticmethod
    def scatter(x, table, n):                      # rows of x summed onto nodes; table [N D'] of row ids, len(x) = none
        pad = torch.cat([x, torch.zeros_like(x[:1])])
        return pad[table].reshape(n, -1, x.shape[-1]).sum(1)


def weights(layer, dtype=torch.float64):
    """matgl TensorNetInteraction -> transposed weights. The last edge linear is reordered from matgl's
    interleaved (unit, part) columns to three blocks of U, one per part (scalar, skew, traceless). The node
    linears are divided by their part's squared basis norm."""
    u = layer.units
    order = torch.arange(3 * u).reshape(u, 3).T.reshape(-1)
    ws = [(l.weight.detach().to(dtype).T.contiguous(), l.bias.detach().to(dtype)) for l in layer.linears_scalar]
    ws[2] = (ws[2][0][:, order].contiguous(), ws[2][1][order].contiguous())
    node = [(l.weight.detach().to(dtype).T / norm).contiguous() for l, norm in zip(layer.linears_tensor, (3, 2, 2) * 2)]
    return {"edge": ws, "node": node, "edge_t": [wt.T.contiguous() for wt, _ in ws],
            "node_t": [wt.T.contiguous() for wt in node]}


def slots(edge_index, n, min_width=0, own=False):
    """Edge list (receiver row 0, sender row 1) -> (edge [S] edge id of each receiver slot, E in pad slots, slot k
    of node i in row k N + i so that a node's slots are D row blocks of N;
    send [S] sender node, 0 in pad slots; table [N D'] slot ids grouped by sender, S = none; D).
    own=True is the message of weights trained before matgl 3 (v2025.1): row 1 receives, and the features an
    edge carries are the receiver's own. The loader sets it. min_width > 0 keeps D stable while atoms move: at
    least min_width, then the next multiple of 8."""
    edge_index, e = edge_index.long(), edge_index.shape[1]
    recv = sender = edge_index[1]
    if not own:
        recv, sender = edge_index
    if min_width:   # the width is a compiled shape: floor it, and above the floor move in steps of 8 slots
        min_width = max(min_width, -(-int(torch.bincount(recv, minlength=1).max()) // 8) * 8)
    edge, d = build_gather(recv, n, e, min_width=min_width)
    edge = torch.from_numpy(edge.astype(np.int64)).reshape(n, d).T.reshape(-1)   # slot-major: row k N + i
    real = (edge < e).nonzero()[:, 0]
    send = torch.zeros(n * d, dtype=torch.long)
    send[real] = sender[edge[real]]
    table, _ = build_gather(send[real], n, len(real), sentinel=-1, min_width=min_width)
    table = torch.from_numpy(table.astype(np.int64))
    table = torch.where(table < 0, torch.tensor(n * d), real[table.clamp(min=0)])
    return edge, send, table, d


EPS = 1e-5  # torch.nn.LayerNorm default, which matgl uses


def norm(o, x, g, b):
    """Layer norm over the last dim. Returns (y, tape)."""
    u = x.shape[-1]
    dev = o.sub(x, o.scale(o.usum(x), 1 / u))
    r = o.rsqrt(o.add(o.scale(o.usum(o.mul(dev, dev)), 1 / u), EPS))
    return o.add(o.mul(o.mul(dev, r), g), b), (dev, r, u)


def norm_t(o, g_y, g, tape):
    dev, r, u = tape
    g_y = o.mul(g_y, g)
    g_dev = o.sub(o.mul(g_y, r), o.mul(dev, o.scale(o.mul(o.mul(r, o.mul(r, r)), o.usum(o.mul(g_y, dev))), 1 / u)))
    return o.sub(g_dev, o.scale(o.usum(g_dev), 1 / u))


def mlp(o, h, ws):
    """Linears with SiLU between them, none after the last. Returns (out, [(input, output) of each SiLU])."""
    act = []
    for k, (wt, b) in enumerate(ws):
        h = o.linear(h, wt, b)
        if k < len(ws) - 1:
            act.append((h, o.silu(h)))
            h = act[-1][1]
    return h, act


def mlp_t(o, g, ws_t, act):
    for k in range(len(ws_t) - 1, -1, -1):
        g = o.linear(g if k == len(ws_t) - 1 else o.silu_t(g, *act[k]), ws_t[k])
    return g


def decompose(o, x, eye):
    """x -> scalar, skew and symmetric traceless parts."""
    xt = o.t(x)
    i = o.mul(o.scale(o.csum(o.mul(x, eye)), 1 / 3), eye)
    return i, o.scale(o.sub(x, xt), 0.5), o.sub(o.scale(o.add(x, xt), 0.5), i)


def decompose_t(o, gi, ga, gs, eye):
    """Reverse of decompose: gradients of the three parts -> gradient of x."""
    tr = o.mul(o.scale(o.csum(o.mul(o.sub(gi, gs), eye)), 1 / 3), eye)
    return o.add(o.add(o.scale(o.sub(ga, o.t(ga)), 0.5), o.scale(o.add(gs, o.t(gs)), 0.5)), tr)


def node_linear(o, x, ws):
    """The three part linears of a node tensor on its 9 independent components -> 9 compact columns."""
    return o.linear9(o.pack9_msg(x), ws)


def node_linear_t(o, g, ws_t):
    """Reverse of node_linear: gradient of the compact columns -> gradient of the node tensor."""
    return o.unpack9_msg(o.linear9(g, ws_t))


def forward(o, w, x, rbf, cut, send, n, eye, one, oe=None):
    """x [3, 3, N, U], rbf [S, R], cut [S, 1], send [S] sender node of each slot. Returns (out, tape).
    Optional `oe` runs the [S, 9 U] edge gather/product in a narrower dtype while `o` keeps the residual stream."""
    oe = oe or o
    t = {}
    h, t["act"] = oe.cast(rbf), []
    for wt, b in w["edge"]:
        p = oe.linear(h, wt, b)
        h = oe.silu(p)
        t["act"].append((p, h))
    t["h"], t["cut"] = h, oe.cast(cut)
    f = oe.expand(oe.mul(h, t["cut"]))                                # [S, 9 U]

    t["x"], t["rn"] = x, o.recip(o.add(o.csum(o.mul(x, x)), one))
    xn = o.mul(x, t["rn"])
    r = node_linear(o, xn, w["node"][:3])
    y = o.unpack9_msg(r)
    g = oe.gather(send, oe.cast(o.cat(r)))                               # [S, 9 U]
    msg = o.unpack9_msg(o.split(o.slot_sum(oe.mul_wide(g, f), n), 9))
    c = o.add(o.mat(msg, y), o.mat(y, msg))
    rc = o.recip(o.add(o.csum(o.mul(c, c)), one))
    cn = o.mul(c, rc)
    dx = o.unpack9_msg(node_linear(o, cn, w["node"][3:]))
    t.update(xn=xn, y=y, g=g, f=f, msg=msg, c=c, rc=rc, cn=cn, dx=dx)
    return o.add(o.add(xn, dx), o.mat(dx, dx)), t


def _unnorm(o, g, v, vn, r):
    """Reverse of vn = v * r, r = 1 / (sum v^2 + 1): gradient of vn -> gradient of v."""
    return o.sub(o.mul(g, r), o.mul(v, o.scale(o.mul(o.csum(o.mul(g, vn)), r), 2.0)))


def backward(o, w, t, g_out, send_table, n, d, eye, oe=None):
    """Gradient of the output -> gradients of (x, rbf, cut); the last as [S, 3 U], to be summed over its row."""
    oe = oe or o
    dx, y, msg = t["dx"], t["y"], t["msg"]
    g_dx = o.add(g_out, o.add(o.mat(g_out, o.t(dx)), o.mat(o.t(dx), g_out)))
    g_cn = node_linear_t(o, o.pack9_msg(g_dx), w["node_t"][3:])
    g_c = _unnorm(o, g_cn, t["c"], t["cn"], t["rc"])
    g_msg = o.add(o.mat(g_c, o.t(y)), o.mat(o.t(y), g_c))
    g_y = o.add(o.mat(o.t(msg), g_c), o.mat(g_c, o.t(msg)))

    g_m = oe.cast(o.cat(o.pack9_msg(g_msg)))                            # [N, 9 U], every slot of a node reads its row
    g_f = oe.fold9(oe.mul_slots(t["g"], g_m, d))
    g_r = o.split(o.cast(oe.scatter(oe.mul_slots(t["f"], g_m, d), send_table, n)), 9)
    g_xn = node_linear_t(o, [o.add(a, b) for a, b in zip(g_r, o.pack9_msg(g_y))], w["node_t"][:3])
    g_x = _unnorm(o, o.add(g_xn, g_out), t["x"], t["xn"], t["rn"])

    g_cut = oe.mul(g_f, t["h"])
    g_h = oe.mul(g_f, t["cut"])
    for wt_t, act in zip(w["edge_t"][::-1], t["act"][::-1]):
        g_h = oe.linear(oe.silu_t(g_h, *act), wt_t)
    return g_x, o.cast(g_h), o.cast(g_cut)
