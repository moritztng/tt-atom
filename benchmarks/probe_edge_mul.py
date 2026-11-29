"""The [S, 9 U] edge products of a TensorNet layer on one chip, as shipped and as candidates: time per call
(device-synced, best of 5) and error against float64 of the same bfloat16 inputs.

    python benchmarks/probe_edge_mul.py --out probe_edge_mul.json [--n 4096 --d 32 --w 1152]
"""
import argparse
import json
import os
import time

import torch

from tt_atom import device as D
from tt_atom.tensornet.tt_ops import TtOps


def main():
    import ttnn
    from bench_orb_perf_dollar_tt import AiclkSampler

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--w", type=int, default=1152)
    a = ap.parse_args()
    n, d, w = a.n, a.d, a.w
    gen = torch.Generator().manual_seed(0)
    bf = lambda *shape: torch.randn(*shape, generator=gen).to(torch.bfloat16)
    g, f, gm = bf(d * n, w), bf(d * n, w), bf(n, w)
    g64, f64, gm64 = g.double(), f.double(), gm.double()
    prod = (g64 * f64).reshape(d, n, w).sum(0)
    spread = gm64.repeat(d, 1)

    def fwd(o, gd, fd, md):                        # shipped: bfloat16 product, cast, float32 tree
        return o.slot_sum(ttnn.multiply(gd, fd), n)

    def fwd_mul32(o, gd, fd, md):                  # the product written as float32, no cast
        return o.slot_sum(ttnn.multiply(gd, fd, dtype=ttnn.float32), n)

    def mul(o, gd, fd, md):
        return ttnn.multiply(gd, fd)

    def bwd(o, gd, fd, md):                        # shipped: the node rows repeated D times, then two products
        m = ttnn.concat([md] * d, dim=0)
        return ttnn.multiply(gd, m), ttnn.multiply(fd, m)

    def bwd_bcast(o, gd, fd, md):                  # the D slot blocks as a dim the node rows broadcast over
        m = ttnn.reshape(md, (1, 1, n, w))
        y = [ttnn.multiply(ttnn.reshape(x, (1, d, n, w)), m) for x in (gd, fd)]
        return tuple(ttnn.reshape(t, (d * n, w)) for t in y)

    want = {"fwd": prod, "fwd_mul32": prod, "mul": g64 * f64, "bwd": g64 * spread, "bwd_bcast": g64 * spread}
    out = {"n": n, "d": d, "w": w, "host_load1": os.getloadavg()[0], "cases": {}}
    with D.device(0) as dev:
        o = TtOps(dev, n, d, 128, dtype=ttnn.float32)
        up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        gd, fd, md = up(g), up(f), up(gm)
        with AiclkSampler() as s:
            for name, fn in (("fwd", fwd), ("fwd_mul32", fwd_mul32), ("mul", mul), ("bwd", bwd), ("bwd_bcast", bwd_bcast)):
                try:
                    ms = []
                    for _ in range(6):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        y = fn(o, gd, fd, md)
                        ttnn.synchronize_device(dev)
                        ms.append(1e3 * (time.perf_counter() - t0))
                    first = y[0] if isinstance(y, tuple) else y
                    got = ttnn.to_torch(first).double().reshape(want[name].shape)
                    rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0],
                           "rel_rms_err": float((got - want[name]).norm() / want[name].norm())}
                    del y, first
                except Exception as err:
                    rec = {"error": repr(err)[:300]}
                out["cases"][name] = rec
                print(name, rec, flush=True)
        fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
        out["opened_nodes"] = sorted({p.rsplit("/", 1)[1] for p in fds if p.startswith("/dev/tenstorrent/")})
        out["aiclk_mhz_during_by_node"] = {k: v for k, v in s.summary().items() if k in out["opened_nodes"]}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
