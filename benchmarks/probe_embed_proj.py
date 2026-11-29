"""The embedding's radial projections on one chip, float32 [S, R] -> three [S, U]: as shipped (one row-form linear
per part), the three weights side by side in one row-form linear, and one split-bfloat16 matmul. Time per call
(device-synced, best of 5) and error against float64.

    python benchmarks/probe_embed_proj.py --out probe_embed_proj.json [--n 4096 --d 32 --u 128 --r 3]
"""
import argparse
import json
import os
import time

import torch

from tt_atom import device as D
from tt_atom import scatter as SC
from tt_atom.tensornet.tt_ops import TtOps


def main():
    import ttnn
    from bench_orb_perf_dollar_tt import AiclkSampler

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--u", type=int, default=128)
    ap.add_argument("--r", type=int, default=3)
    a = ap.parse_args()
    s, u, r = a.n * a.d, a.u, a.r
    gen = torch.Generator().manual_seed(0)
    x, w, b = torch.rand(s, r, generator=gen), torch.randn(r, 3 * u, generator=gen), torch.randn(1, 3 * u, generator=gen)
    want = x.double() @ w.double() + b.double()

    out = {"s": s, "u": u, "r": r, "host_load1": os.getloadavg()[0], "cases": {}}
    with D.device(0) as dev:
        o = TtOps(dev, a.n, a.d, u, dtype=ttnn.float32)
        xd, bd = o.up(x), o.up(b)
        parts = [(o.weight(w[:, p * u:(p + 1) * u]), o.up(b[:, p * u:(p + 1) * u])) for p in range(3)]
        rows, split = o.weight(w), SC.const(w, dev, ttnn.float32)

        cases = {
            "three_row_form": lambda: ttnn.concat([o.linear(xd, wt, bp) for wt, bp in parts], dim=-1),
            "three_row_form_no_concat": lambda: [o.linear(xd, wt, bp) for wt, bp in parts],
            "one_row_form": lambda: o.linear(xd, rows, bd),
            "one_split_matmul": lambda: ttnn.add(SC.mm(xd, split, o.cfg, ttnn), bd),
        }
        with AiclkSampler() as smp:
            for name, fn in cases.items():
                try:
                    ms = []
                    for _ in range(6):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        y = fn()
                        ttnn.synchronize_device(dev)
                        ms.append(1e3 * (time.perf_counter() - t0))
                    rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0]}
                    if not isinstance(y, list):
                        got = ttnn.to_torch(y).double()
                        rec["rel_rms_err"] = float((got - want).norm() / want.norm())
                        rec["rel_mean_err"] = float((got - want).mean() / want.abs().mean())
                    del y
                except Exception as err:
                    rec = {"error": repr(err)[:300]}
                out["cases"][name] = rec
                print(name, rec, flush=True)
        fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
        out["opened_nodes"] = sorted({p.rsplit("/", 1)[1] for p in fds if p.startswith("/dev/tenstorrent/")})
        out["aiclk_mhz_during_by_node"] = {k: v for k, v in smp.summary().items() if k in out["opened_nodes"]}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
