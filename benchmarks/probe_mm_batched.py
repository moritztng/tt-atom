"""The blocked float32 linear ([rows, K] x [K, U] as K/32 matmuls of one inner tile each, added in float32) against
the same blocks run as ONE batched matmul [K/32, rows, 32] x [K/32, 32, U] per bfloat16 part, then added.
Time per call (device-synced, best of 5) and error against float64, at the node row counts of the 4096-atom step.

    python benchmarks/probe_mm_batched.py --out probe_mm_batched.json [--u 128]
"""
import argparse
import json
import os
import time

import torch

from tt_atom import device as D
from tt_atom import scatter as SC


def main():
    import ttnn
    from bench_orb_perf_dollar_tt import AiclkSampler

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--u", type=int, default=128)
    a = ap.parse_args()
    gen, u, nb = torch.Generator().manual_seed(0), a.u, a.u // 32
    out = {"u": u, "host_load1": os.getloadavg()[0], "cases": {}}
    with D.device(0) as dev, AiclkSampler() as smp:
        cfg = D.compute_kernel_config()
        hw = torch.randn(u, u, generator=gen) / u ** 0.5
        blocks = [SC.const(hw[i:i + 32], dev, ttnn.float32) for i in range(0, u, 32)]
        stacked = SC.const(hw.reshape(nb, 32, u), dev, ttnn.float32)
        for rows in (4096, 12288, 20480, 131072):
            hx = torch.randn(rows, u, generator=gen)
            x = ttnn.from_torch(hx, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            want = ttnn.to_torch(x).double() @ hw.double()
            cols = lambda t: [ttnn.slice(t, [0, c * 32], [rows, (c + 1) * 32]) for c in range(nb)]

            def now():
                y = None
                for c, w in zip(cols(x), blocks):
                    term = SC.mm(c, w, cfg, ttnn)
                    y = term if y is None else ttnn.add(y, term)
                return y

            def batched(reduce):
                xb = ttnn.concat([ttnn.reshape(c, (1, rows, 32)) for c in cols(x)], dim=0)
                y = SC.mm(xb, stacked, cfg, ttnn)                               # [nb, rows, u]
                if reduce == "sum":
                    return ttnn.reshape(ttnn.sum(y, dim=0), (rows, u))
                part = [ttnn.reshape(ttnn.slice(y, [b, 0, 0], [b + 1, rows, u]), (rows, u)) for b in range(nb)]
                return ttnn.add(ttnn.add(part[0], part[1]), ttnn.add(part[2], part[3])) if nb == 4 else sum(part[1:], part[0])

            cases = {"blocks, one matmul each (now)": now, "batched, slices added": lambda: batched("add"),
                     "batched, ttnn.sum": lambda: batched("sum"), "single split matmul (K = 128, biased)": lambda: SC.mm(x, SC.const(hw, dev, ttnn.float32), cfg, ttnn)}
            for name, run in cases.items():
                try:
                    ms = []
                    for _ in range(6):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        r = run()
                        ttnn.synchronize_device(dev)
                        ms.append(1e3 * (time.perf_counter() - t0))
                    got = ttnn.to_torch(r).double().reshape(rows, u)
                    rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0], "rel_rms_err": float((got - want).norm() / want.norm()),
                           "mean_signed_err": float((got - want).mean())}
                    del r
                except Exception as err:
                    rec = {"error": repr(err)[:300]}
                out["cases"][f"[{rows},{u}] {name}"] = rec
                print(rows, name, rec, flush=True)
        fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
        out["opened_nodes"] = sorted({p.rsplit("/", 1)[1] for p in fds if p.startswith("/dev/tenstorrent/")})
        out["aiclk_mhz_during_by_node"] = {k: v for k, v in smp.summary().items() if k in out["opened_nodes"]}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
