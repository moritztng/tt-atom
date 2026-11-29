"""Ways to sum each node's D slot rows of a bfloat16 [D N, W] edge tensor into float32 [N, W] on one chip: time per
call (device-synced, best of 5) and error against float64. The rows cancel ~100x over the slots, like the vector and
tensor parts on a lattice, so a sum that truncates shows up in the error.

    python benchmarks/probe_slot_sum.py --out probe_slot_sum.json [--n 4096 --d 48 --w 1152]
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
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--w", type=int, default=1152)
    a = ap.parse_args()
    n, d, w = a.n, a.d, a.w
    g = torch.Generator().manual_seed(0)
    half = torch.randn(d // 2, n, w, generator=g)
    x = torch.cat([half, -half + 0.01 * torch.randn(d // 2, n, w, generator=g)]).reshape(d * n, w).to(torch.bfloat16)
    want = x.double().reshape(d, n, w).sum(0)

    def tree(o, xd):
        return o.slot_sum(xd, n)

    def tree_mixed_add(o, xd):                     # first level adds the bfloat16 halves straight into float32
        h = d // 2
        y = ttnn.add(ttnn.slice(xd, [0, 0], [h * n, w]), ttnn.slice(xd, [h * n, 0], [2 * h * n, w]), dtype=ttnn.float32)
        return TtOps(o.dev, n, h, o.u, dtype=ttnn.float32).slot_sum(y, n)

    def sum_dim0(o, xd):
        return ttnn.sum(ttnn.reshape(ttnn.typecast(xd, ttnn.float32), (d, n, w)), dim=0)

    def sum_dim1(o, xd):
        return ttnn.sum(ttnn.reshape(ttnn.typecast(xd, ttnn.float32), (1, d, n, w)), dim=1)

    def typecast_only(o, xd):                      # the floor every float32 variant pays
        return ttnn.typecast(xd, ttnn.float32)

    out = {"n": n, "d": d, "w": w, "host_load1": os.getloadavg()[0], "cases": {}}
    with D.device(0) as dev:
        o = TtOps(dev, n, d, 128, dtype=ttnn.float32)
        xd = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        with AiclkSampler() as s:
            for name, fn in (("tree", tree), ("tree_mixed_add", tree_mixed_add), ("sum_dim0", sum_dim0), ("sum_dim1", sum_dim1),
                             ("typecast_only", typecast_only)):
                try:
                    ms = []
                    for _ in range(6):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        y = fn(o, xd)
                        ttnn.synchronize_device(dev)
                        ms.append(1e3 * (time.perf_counter() - t0))
                    rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0]}
                    if name != "typecast_only":
                        got = ttnn.to_torch(y).double().reshape(n, w)
                        rec["rel_rms_err"] = float((got - want).norm() / want.norm())
                        rec["rel_mean_err"] = float((got - want).mean() / want.abs().mean())
                    del y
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
