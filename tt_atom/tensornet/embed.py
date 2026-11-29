"""The TensorNet embedding block, forward and reverse, over the ops of tt_atom.tensornet.layer.

Edges sit in the receiver's padded slots like in the interaction layer. What depends on the atoms' species only
(the pair embedding z) and the geometry of each edge (27 scalars: the components of the identity, of the skew
tensor and of the traceless tensor of its unit vector) come from the host; the block returns the gradient of
those 27 scalars, of the radial basis and of the cutoff, and the host finishes the chain to positions.
"""
import torch

from . import layer as L


def weights(emb, dtype=torch.float64):
    """matgl TensorEmbedding -> transposed weights; the last scalar linear reordered to one block of U per part."""
    u = emb.units
    order = torch.arange(3 * u).reshape(u, 3).T.reshape(-1)
    lin = lambda l: (l.weight.detach().to(dtype).T.contiguous(), l.bias.detach().to(dtype))
    proj = [lin(l) for l in (emb.distance_proj1, emb.distance_proj2, emb.distance_proj3)]
    sc = [lin(l) for l in emb.linears_scalar]
    sc[1] = (sc[1][0][:, order].contiguous(), sc[1][1][order].contiguous())
    node = [l.weight.detach().to(dtype).T.contiguous() for l in emb.linears_tensor]
    # reverse of a projection: [W^T | b], so one product gives the gradient of the basis and of the bias term
    return {"proj": proj, "proj_t": [torch.cat([wt.T, b[:, None]], 1).contiguous() for wt, b in proj], "scalar": sc,
            "scalar_t": [wt.T.contiguous() for wt, _ in sc], "node": node, "node_t": [wt.T.contiguous() for wt in node],
            "ln": (emb.init_norm.weight.detach().to(dtype), emb.init_norm.bias.detach().to(dtype))}


def pair(emb, z, edge_index, dtype=torch.float64):
    """Species part of every edge's message, [E, U]. Constant in the positions."""
    x = emb.emb.weight.detach().to(dtype)[z]
    return torch.cat([x[edge_index[0]], x[edge_index[1]]], -1) @ emb.emb2.weight.detach().to(dtype).T + emb.emb2.bias.detach().to(dtype)


def _trig(r, cutoff):
    """sin and cos of pi r / cutoff, the one angle the radial basis and the cutoff are both built from."""
    x = torch.pi * r / cutoff
    return torch.sin(x), torch.cos(x)


def radial(r, cutoff, max_n, trig=None):
    """Distances [E] -> ([E, max_n], its derivative in r): matgl's smooth spherical Bessel basis (Kocer's
    orthogonalised sinc pairs). The orthogonalisation is linear, so the derivative goes through the same recursion.
    The basis needs sin and cos of the first max_n + 1 multiples of pi r / cutoff: the angle-addition recurrence
    gives them from one sin and one cos per edge."""
    s1, c1 = trig or _trig(r, cutoff)
    s, c = [s1], [c1]
    for _ in range(max_n):
        s, c = s + [s[-1] * c1 + c[-1] * s1], c + [c[-1] * c1 - s[-1] * s1]
    m = torch.arange(1, max_n + 2, dtype=r.dtype)
    sinc = torch.stack(s, 1) / (r[:, None] * m * torch.pi / cutoff)                           # [E, max_n + 1]
    dsinc = (torch.stack(c, 1) - sinc) / r[:, None]
    k = torch.arange(max_n, dtype=r.dtype)
    coef = (-1) ** k * 2 ** 0.5 * torch.pi / cutoff ** 1.5 * (k + 1) * (k + 2) / torch.sqrt((k + 1) ** 2 + (k + 2) ** 2)
    f = torch.stack([coef * (sinc[:, :-1] + sinc[:, 1:]), coef * (dsinc[:, :-1] + dsinc[:, 1:])])   # value, d/dr
    e = k ** 2 * (k + 2) ** 2 / (4 * (k + 1) ** 4 + 1)
    d, g = [1.0], [f[..., 0]]
    for i in range(1, max_n):
        d.append(1 - float(e[i]) / d[-1])
        g.append((f[..., i] + (float(e[i]) / d[i - 1]) ** 0.5 * g[-1]) / d[i] ** 0.5)
    return torch.stack(g, 2).unbind(0)


def cosine_cutoff(r, cutoff, trig=None):
    """Distances [E] inside the cutoff -> ([E, 1], its derivative in r)."""
    s, c = trig or _trig(r, cutoff)
    return 0.5 * (c[:, None] + 1), -0.5 * torch.pi / cutoff * s[:, None]


def geometry(v):
    """Unit edge vectors [E, 3] -> [E, 8]: the 3 skew and 5 symmetric-traceless independent components
    (-vz, vy, -vx, s00, s11, s01, s02, s12). The identity part is constant 1 on the diagonal and has zero gradient."""
    x, y, z = v.unbind(1)
    return torch.stack([-z, y, -x, x * x - 1 / 3, y * y - 1 / 3, x * y, x * z, y * z], 1)


def geometry_grad(v, g):
    """The gradient [E, 8] on geometry(v) -> the gradient [E, 3] on the edge vector r v, per unit of 1 / r: the
    chain through v, with the part along v (which only rescales the vector) projected out."""
    x, y, z = v.unbind(1)
    gv = torch.stack([2 * x * g[:, 3] + y * g[:, 5] + z * g[:, 6] - g[:, 2], 2 * y * g[:, 4] + x * g[:, 5] + z * g[:, 7] + g[:, 1],
                      x * g[:, 6] + y * g[:, 7] - g[:, 0]], 1)
    return gv - v * (v * gv).sum(1, keepdim=True)


def _add_all(o, xs):
    out = xs[0]
    for x in xs[1:]:
        out = o.add(out, x)
    return out


def forward(o, w, z, rbf, cut, geo, n):
    """z [S, U], rbf [S, R], cut [S, 1], geo 8 columns [S, 1]. Returns (X [3, 3, N, U], tape)."""
    lin = [o.linear(rbf, wt, b) for wt, b in w["proj"]]
    zw = [o.mul(o.mul(l, cut), z) for l in lin]                               # [S, U] per part
    edge = o.cat([zw[0], *(o.mul(zw[1], geo[k]) for k in range(3)), *(o.mul(zw[2], geo[k]) for k in range(3, 8))])
    parts = o.unpack9_embed(o.slot_sum(edge, n))
    x0 = o.add(o.add(parts[0], parts[1]), parts[2])

    h, ln = L.norm(o, o.csum(o.mul(x0, x0)), *w["ln"])
    pre, act = L.mlp(o, h, w["scalar"])
    h = o.silu(pre)
    f = o.split(h, 3)                                                         # [1, 1, N, U] per part
    lp = [o.linear(p, wt) for p, wt in zip(parts, w["node"])]
    out = o.add(o.add(o.mul(lp[0], f[0]), o.mul(lp[1], f[1])), o.mul(lp[2], f[2]))
    return out, dict(rbf=rbf, zw=zw, z=z, cut=cut, geo=geo, x0=x0, ln=ln, act=act, last=(pre, h), f=f, lp=lp)


def backward(o, w, t, g_out, d):
    """Gradient of X -> gradients of (rbf [S, R], cut [S, 1], geo [S, 8])."""
    g_h = o.cat([o.csum(o.mul(g_out, p)) for p in t["lp"]])
    g_h = L.mlp_t(o, o.mul(g_h, o.silu_grad(*t["last"])), w["scalar_t"], t["act"])
    g_x0 = o.mul(o.scale(t["x0"], 2.0), L.norm_t(o, g_h, w["ln"][0], t["ln"]))
    g_parts = [o.add(o.linear(o.mul(g_out, f), wt_t), g_x0) for f, wt_t in zip(t["f"], w["node_t"])]
    rows = o.split(o.pack9_embed(g_parts), 9)                                 # [N, U] per compact component
    slot = lambda x, k: o.mul_slots(x, rows[k], d)                            # each of a node's D slots reads its row

    g_geo = [o.usum(slot(t["zw"][1 if k < 3 else 2], k + 1)) for k in range(8)]
    g_z = [slot(t["z"], 0),
           o.mul(_add_all(o, [slot(t["geo"][k], k + 1) for k in range(3)]), t["z"]),
           o.mul(_add_all(o, [slot(t["geo"][k], k + 1) for k in range(3, 8)]), t["z"])]
    # zw = (rbf W + b) cut z, so with h = (g z) [W^T | b], [S, R + 1]: g_rbf = cut h[:, :R], g_cut = h[:, :R] . rbf + h[:, R]
    h = _add_all(o, [o.linear(g, wt_t) for g, wt_t in zip(g_z, w["proj_t"])])
    r = t["rbf"].shape[-1]
    h, cols = o.split(h, r + 1), o.split(t["rbf"], r)
    g_cut = _add_all(o, [o.mul(a, b) for a, b in zip(h, cols)] + [h[r]])
    return o.mul(o.cat(h[:r]), t["cut"]), g_cut, o.cat(g_geo)
