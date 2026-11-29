"""Does ttnn.concat keep float32? Crossfeed item 24: DFD read ~8e-4 relative (bf16 rounding) on a float32 concat of
parts that are not all 16 wide. One concat per part-width set and layout against torch.cat; 0.0 = exact."""
import argparse, json

import torch

from tt_atom import device as D


def main():
    import ttnn

    ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args()
    g, out = torch.Generator().manual_seed(0), {}
    with D.device(0) as dev:
        def run(name, shapes, dim, layout):
            xs = [torch.randn(*s, generator=g) for s in shapes]
            want = torch.cat(xs, dim=dim)
            try:
                got = ttnn.to_torch(ttnn.concat([ttnn.from_torch(x, dtype=ttnn.float32, layout=layout, device=dev) for x in xs], dim=dim)).reshape(want.shape)
                rel = ((got - want).abs() / want.abs().clamp_min(1e-30))
                out[name] = {"max_rel": float(rel.max()), "rms_rel": float((got - want).norm() / want.norm())}
            except Exception as e:
                out[name] = "ERR " + str(e)[:120]
            print(name, out[name], flush=True)

        T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        widths = {"1x9": [1] * 9, "16x9": [16] * 9, "64x9": [64] * 9, "64x27": [64] * 27, "64x3": [64] * 3, "64_192_320": [64, 192, 320],
                  "8_24": [8, 24], "3_5": [3, 5], "128_128": [128, 128], "32_96": [32, 96], "48_80": [48, 80], "1_64": [1, 64], "17_15": [17, 15]}
        for n in (1000, 4096):
            for wn, ws in widths.items():
                for ln, lay in (("tile", T), ("rm", R)):
                    run(f"2d_n{n}_{wn}_{ln}", [(n, w) for w in ws], 1, lay)
        for u in (64, 48):                                   # tensornet stack: [1,1,N,U] over dim 1 then dim 0, cat over dim -1
            run(f"4d_dim1_u{u}", [(1, 1, 4096, u)] * 3, 1, T)
            run(f"4d_dim0_u{u}", [(1, 3, 4096, u)] * 3, 0, T)
            run(f"4d_dimm1_u{u}", [(3, 3, 1000, u)] * 2, -1, T)
            run(f"3d_dim0_u{u}", [(1, 1000, u)] * 4, 0, T)
        run("2d_dim0_tile", [(1000, 64), (333, 64)], 0, T)
        run("3d_dim1_mace", [(4, 100, 20), (4, 37, 20)], 1, T)
    bad = {k: v for k, v in out.items() if not (isinstance(v, dict) and v["max_rel"] == 0.0)}
    out["_summary"] = {"cases": len(out), "inexact": sorted(bad)}
    print(json.dumps(out["_summary"]))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
