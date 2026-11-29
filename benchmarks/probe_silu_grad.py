"""Ways to form g * silu'(x) on one chip when y = silu(x) is kept from the forward pass, silu'(x) = sigmoid(x) (1 + x - y):
the five separate ops against forms that fold the +1 and the sigmoid into a binary op. Time per call (device-synced,
best of 5) and error against float64, at the edge shape [D N, U] and the node shape [N, U].

    python benchmarks/probe_silu_grad.py --out probe_silu_grad.json [--n 4096 --d 32 --u 128]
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
    gen = torch.Generator().manual_seed(0)
    out = {"n": a.n, "d": a.d, "u": a.u, "host_load1": os.getloadavg()[0], "cases": {}}
    U, plus1, sig = ttnn.UnaryWithParam, ttnn.UnaryWithParam(ttnn.UnaryOpType.ADD_UNARY_SFPU, 1.0), ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
    with D.device(0) as dev, AiclkSampler() as smp:
        for rows in (a.d * a.n, a.n):
            hx, hg = 3 * torch.randn(rows, a.u, generator=gen), torch.randn(rows, a.u, generator=gen)
            for dt in ("float32", "bfloat16"):
                up = lambda v: ttnn.from_torch(v, dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT, device=dev)
                x, g = up(hx), up(hg)
                y = ttnn.silu(x)
                x64, g64, y64 = (ttnn.to_torch(t).double() for t in (x, g, y))
                want = g64 * torch.sigmoid(x64) * (1 + x64 - y64)      # the float64 value of what the card was given
                true = g64 * torch.sigmoid(x64) * (1 + x64 * (1 - torch.sigmoid(x64)))   # with float64 silu: adds y's own error
                cases = {
                    "5 ops (now)": lambda: ttnn.multiply(g, ttnn.multiply(ttnn.sigmoid(x), ttnn.add(ttnn.subtract(x, y), 1.0))),
                    "sub with +1 folded, 4 ops": lambda: ttnn.multiply(g, ttnn.multiply(ttnn.sigmoid(x), ttnn.subtract(x, y, activations=[plus1]))),
                    "sub+1 and sigmoid folded, 3 ops": lambda: ttnn.multiply(x, ttnn.multiply(g, ttnn.subtract(x, y, activations=[plus1])), input_tensor_a_activations=[sig]),
                    "sigmoid folded only, 4 ops": lambda: ttnn.multiply(x, ttnn.multiply(g, ttnn.add(ttnn.subtract(x, y), 1.0)), input_tensor_a_activations=[sig]),
                    "addcmul q + q (x - y), 4 ops": lambda: (lambda q: ttnn.addcmul(q, q, ttnn.subtract(x, y), value=1.0))(ttnn.multiply(g, ttnn.sigmoid(x))),
                    "one op: sigmoid": lambda: ttnn.sigmoid(x),
                    "one op: multiply": lambda: ttnn.multiply(g, x),
                }
                for name, run in cases.items():
                    try:
                        ms = []
                        for _ in range(6):
                            ttnn.synchronize_device(dev)
                            t0 = time.perf_counter()
                            r = run()
                            ttnn.synchronize_device(dev)
                            ms.append(1e3 * (time.perf_counter() - t0))
                        rec = {"ms_best_of_5": min(ms[1:]), "ms_first": ms[0]}
                        if not name.startswith("one op"):
                            got = ttnn.to_torch(r).double()
                            rec["rel_rms_err"] = float((got - want).norm() / want.norm())
                            rec["rel_rms_err_vs_float64_silu"] = float((got - true).norm() / true.norm())
                            rec["mean_signed_err"] = float((got - want).mean())
                        del r
                    except Exception as err:
                        rec = {"error": repr(err)[:300]}
                    out["cases"][f"{dt} [{rows},{a.u}] {name}"] = rec
                    print(dt, rows, name, rec, flush=True)
        fds = (os.path.realpath(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd"))
        out["opened_nodes"] = sorted({p.rsplit("/", 1)[1] for p in fds if p.startswith("/dev/tenstorrent/")})
        out["aiclk_mhz_during_by_node"] = {k: v for k, v in smp.summary().items() if k in out["opened_nodes"]}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
