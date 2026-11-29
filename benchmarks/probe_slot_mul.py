"""What it costs on one chip to multiply an edge tensor [D N, U] by a node tensor [N, U] read by each of the node's
D slot blocks: the node rows written out D times and cut into columns, against a product that broadcasts over
the slot dim. Time per call (device-synced, best of 5) and error against float64.

    python benchmarks/probe_slot_mul.py --out probe_slot_mul.json [--n 4096 --d 32 --u 128]
"""
import argparse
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
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--u", type=int, default=128)
    a = ap.parse_args()
    n, d, u = a.n, a.d, a.u
    gen = torch.Generator().manual_seed(0)
    host = {"edge": torch.randn(d * n, u, generator=gen), "edge2": torch.randn(d * n, u, generator=gen),
            "col": torch.randn(d * n, 1, generator=gen), "node": torch.randn(n, u, generator=gen),
            "node9": torch.randn(n, 9 * u, generator=gen)}
    out = {"n": n, "d": d, "u": u, "host_load1": os.getloadavg()[0], "cases": {}}
    with D.device(0) as dev, AiclkSampler() as smp:
        for dt in ("float32", "bfloat16"):
            c = {k: ttnn.from_torch(v, dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=dev) for k, v in host.items()}
            cut = lambda x, k: [ttnn.slice(x, [0, i * u], [x.shape[0], (i + 1) * u]) for i in range(k)]
            slots = lambda x, m: ttnn.reshape(ttnn.multiply(ttnn.reshape(x, (1, d, n, x.shape[-1])), ttnn.reshape(m, (1, 1, n, u))), (d * n, u))
            rep = lambda m: m.repeat(d, 1).double()
            cases = {
                "same shape [S,U] x [S,U]": (lambda: ttnn.multiply(c["edge"], c["edge2"]), lambda: host["edge"].double() * host["edge2"]),
                "column [S,U] x [S,1]": (lambda: ttnn.multiply(c["edge"], c["col"]), lambda: host["edge"].double() * host["col"]),
                "slots [1,D,N,U] x [1,1,N,U]": (lambda: slots(c["edge"], c["node"]), lambda: host["edge"].double() * rep(host["node"])),
                "slots column [1,D,N,1] x [1,1,N,U]": (lambda: slots(c["col"], c["node"]), lambda: host["col"].double() * rep(host["node"])),
                "spread [N,9U] to [S,9U] and cut in 9": (lambda: cut(ttnn.concat([c["node9"]] * d, dim=0), 9)[8], lambda: rep(host["node9"])[:, 8 * u:]),
                "cut [N,9U] in 9": (lambda: cut(c["node9"], 9)[8], lambda: host["node9"][:, 8 * u:].double()),
            }
            for name, (run, want) in cases.items():
                try:
                    ms = []
                    for _ in range(6):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        r = run()
                        ttnn.synchronize_device(dev)
                        ms.append(1e3 * (time.perf_counter() - t0))
                    w = want()
                    rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0], "rel_rms_err": float((ttnn.to_torch(r).double() - w).norm() / w.norm())}
                    del r
                except Exception as err:
                    rec = {"error": repr(err)[:200]}
                out["cases"][f"{dt} {name}"] = rec
                print(dt, name, rec, flush=True)
        fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
        out["opened_nodes"] = sorted({p.rsplit("/", 1)[1] for p in fds if p.startswith("/dev/tenstorrent/")})
        out["aiclk_mhz_during_by_node"] = {k: v for k, v in smp.summary().items() if k in out["opened_nodes"]}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
