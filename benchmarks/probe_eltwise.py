"""What an edge-sized elementwise op costs on one chip by dtype, broadcast form and ttnn implementation
(use_legacy): time per call (device-synced, best of 5) and error against float64.

    python benchmarks/probe_eltwise.py --out probe_eltwise.json [--s 131072 --u 128]
"""
import argparse
import itertools
import json
import os
import time

import torch

from tt_atom import device as D


def main():
    import ttnn
    from bench_orb_perf_dollar_tt import AiclkSampler

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=int, default=131072)
    ap.add_argument("--u", type=int, default=128)
    a = ap.parse_args()
    s, u = a.s, a.u
    gen = torch.Generator().manual_seed(0)
    shapes = {"full": (s, u), "col": (s, 1), "row": (1, u)}
    out = {"s": s, "u": u, "host_load1": os.getloadavg()[0], "cases": {}}
    with D.device(0) as dev, AiclkSampler() as smp:
        for dt in ("float32", "bfloat16"):
            host = {k: torch.randn(*v, generator=gen).to(getattr(torch, dt)) for k, v in shapes.items()}
            host["full2"] = torch.randn(s, u, generator=gen).to(getattr(torch, dt))
            card = {k: ttnn.from_torch(v.float(), dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=dev) for k, v in host.items()}
            for op, (x, y), legacy in itertools.product(("multiply", "add"), (("full", "full2"), ("full", "col"), ("full", "row"), ("col", "row")),
                                                        (None, True, False)):
                name = f"{op} {dt} {x} {y} legacy={legacy}"
                kw = {} if legacy is None else {"use_legacy": legacy}
                try:
                    ms = []
                    for _ in range(6):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        r = getattr(ttnn, op)(card[x], card[y], **kw)
                        ttnn.synchronize_device(dev)
                        ms.append(1e3 * (time.perf_counter() - t0))
                    want = getattr(torch, op)(host[x].double(), host[y].double())
                    rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0],
                           "rel_rms_err": float((ttnn.to_torch(r).double() - want).norm() / want.norm())}
                    del r
                except Exception as err:
                    rec = {"error": repr(err)[:200]}
                out["cases"][name] = rec
                print(name, rec, flush=True)
        fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
        out["opened_nodes"] = sorted({p.rsplit("/", 1)[1] for p in fds if p.startswith("/dev/tenstorrent/")})
        out["aiclk_mhz_during_by_node"] = {k: v for k, v in smp.summary().items() if k in out["opened_nodes"]}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
