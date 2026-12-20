"""Device + kernel-configuration helpers for TT-Atom.

Everything that touches a Tenstorrent card goes through here so the numerics policy lives
in one place. The policy (validated on Blackhole p150):

  * matmul accumulation in fp32 (``fp32_dest_acc_en=True``) at ``HiFi4`` fidelity, with
    ``packer_l1_acc=True`` -- this is what gives matmul PCC ~1.0 vs torch.
  * weights default to ``bfloat16``; ``--fast`` mode may store weights as ``bfloat8_b`` but
    keeps the fp32/HiFi4 accumulation above (only the operands get cheaper, not the math).

``import ttnn`` is done lazily inside functions so that ``import tt_atom`` never opens or
probes a device.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager

# Three measured wins landed on the source-ttnn build (branch ``moritztng/tt-atom``, carrying
# UMA's custom ``fused_rotate``/``fused_rotate_gc``/``fused_gate``/``fused_ln_bw`` kernels):
#   * ``fused_lnbw``  -- one-kernel radial-LayerNorm backward vs ~15 ttnn ops. A pure kernel fuse,
#                       win at every system size -> default ON when the kernel is present.
#   * ``device_ede`` -- moves the radial-MLP fwd+bw (the largest per-step host cost) onto the device
#                       inside the captured trace. Size-dependent: a ~2x traced-step win at large
#                       systems (512 atoms -> 2.00x, 216 -> 1.87x) but a regression on small ones
#                       (9 atoms / E=72 -> 0.85x: the device path's overhead exceeds the tiny host
#                       radial cost it saves). Default OFF; opt in with TT_ATOM_DEVICE_EDE=1 for
#                       bulk/large MD. A per-graph size gate is the right eventual default but needs
#                       the EdgeDegreeEmbedding constructed lazily per graph (not at Backbone build).
#   * ``bf8_edge``   -- bf8 edge-activation dataflow (DRAM-bandwidth win on the fat [E,nsph*C] mats).
#                       Same size-dependence: win at large E, typecast overhead dominates at small E.
#                       Default OFF; opt in with TT_ATOM_BF8_EDGE=1 for large systems.
# Re-measured 2026-07-12 on current master (real uma-s bundle, Blackhole p150, card 0).
#
# The ``=1`` opt-in is honored only when the capability is present, so setting it on a stock ttnn
# wheel (e.g. 0.68, which lacks the custom kernels) downgrades to the safe path instead of crashing
# -- the ESMFold2 ``fuse_swiglu`` build-probe pattern. ``=0`` always forces off. The *default* is
# the capability probe for fused_lnbw and OFF for the two size-dependent wins.
_CAP_CACHE: dict = {}

# Module caches that hold device tensors register here. A closed device's tensors must never be
# reused: a reopened device can get the same python id, and a kernel built on a stale tensor
# segfaults. close_device() empties every registered cache while the device is still open.
_DEVICE_CACHES: list[dict] = []


def device_cache() -> dict:
    """A new module-level cache of device tensors, emptied by every close_device()."""
    d: dict = {}
    _DEVICE_CACHES.append(d)
    return d


def clear_device_caches():
    for d in _DEVICE_CACHES:
        d.clear()


def close_device(dev):
    """Drop every cached device tensor, then close ``dev``. Use this instead of ttnn.close_device."""
    import ttnn

    clear_device_caches()
    ttnn.close_device(dev)


def _experimental_ops():
    """The ttnn experimental-ops module, or ``None`` if ttnn / the submodule isn't importable.
    Imported lazily so ``import tt_atom`` never pulls ttnn or opens a device."""
    try:
        import ttnn._ttnn.operations.experimental as e  # noqa: PLC0415
        return e
    except Exception:
        return None


def _cap(*ops: str) -> bool:
    """Cached probe: are all ``ops`` present on the installed ttnn's experimental module? False on
    stock ttnn wheels that lack UMA's custom kernels (the fallback trigger)."""
    key = "cap:" + ",".join(ops)
    return _CAP_CACHE.setdefault(key, bool(
        (e := _experimental_ops()) is not None and all(hasattr(e, o) for o in ops)))


def _flag(env: str, *, default_on: bool, cap: bool) -> bool:
    """``=1`` forces on (but only where the capability ``cap`` holds -- silently no-op on a stock
    ttnn that lacks the kernel, instead of crashing); ``=0`` forces off; unset -> ``cap`` when
    ``default_on`` else OFF."""
    v = os.environ.get(env)
    if v == "1":
        return cap
    if v == "0":
        return False
    return cap if default_on else False


def flag(env: str, *, default_on: bool) -> bool:
    """``=1`` on, ``=0`` off, unset or unrecognised -> ``default_on``.

    The one truth predicate for TT-Atom's boolean env gates; ``_flag`` is this plus a capability
    probe. Use it for gates whose path needs no custom kernel.
    """
    return _flag(env, default_on=default_on, cap=True)


def require_uma_kernels() -> None:
    """Raise unless the installed ttnn carries UMA's rotation kernels.

    UMA's per-edge Wigner rotation has no stock-ttnn path (see ``rotation.py``), so a pip ``ttnn``
    wheel cannot run it. Checked before a device is opened, so the user reads this instead of an
    ``AttributeError`` from inside the first forward."""
    if not _cap("fused_rotate", "fused_rotate_gc"):
        raise RuntimeError(
            "UMA needs a source tt-metal build with the fused_rotate op, and the installed ttnn "
            "does not have it. Build the pinned tt-metal commit from the README Install section, "
            "or use Orb-v3, MACE or TensorNet, which run on the stock ttnn wheel.")


def device_ede() -> bool:
    """Whether the edge-degree embedding (node init) is computed on device inside the trace.

    Moves the largest per-step host cost (the radial-MLP fwd+bw over E edges) onto the device inside
    the captured trace (see tt_atom/edge_degree.py). Size-dependent: ~2x traced-step win at large
    systems, a small regression under ~100 edges (the device path overhead exceeds the host radial
    cost it saves). Default OFF; ``TT_ATOM_DEVICE_EDE=1`` opts in (honored only on the source-ttnn
    build carrying ``fused_rotate``)."""
    return _flag("TT_ATOM_DEVICE_EDE", default_on=False, cap=_cap("fused_rotate"))


def bf8_edge() -> bool:
    """Whether the edgewise message dataflow runs in bfloat8_b (the E-sized [E,nsph*C] activations
    that dominate the bandwidth-bound device replay). The device replay is DRAM-bandwidth bound on
    these activations (bf8 halves the traffic -> ~2x on the fat matmuls at large E; measured), NOT
    compute-bound (HiFi4==LoFi) nor weight-bound (bf8 weights alone = 1.00x). The bf16<->bf8
    boundary sits at the SMALL N-sized node features (gather input / scatter output), so there is no
    per-edge typecast overhead. Node residual stream + norms stay bf16. Size-dependent (typecast
    overhead dominates at small E). Default OFF; ``TT_ATOM_BF8_EDGE=1`` opts in (honored only on the
    source-ttnn build whose ``fused_rotate``/``fused_rotate_gc``/``fused_gate`` kernels accept bf8)."""
    return _flag("TT_ATOM_BF8_EDGE", default_on=False,
                 cap=_cap("fused_rotate", "fused_rotate_gc", "fused_gate"))


def fused_lnbw() -> bool:
    """Whether the radial-MLP LayerNorm backward routes through the custom ``fused_ln_bw`` kernel
    (one launch: mean/rstd + dx with W L1-resident, vs ~15 ttnn ops). A pure kernel fuse, win at
    every system size. Default ON when ``fused_ln_bw`` is present (source-ttnn build); OFF on stock
    ttnn. ``TT_ATOM_FUSED_LNBW=0/1`` overrides."""
    return _flag("TT_ATOM_FUSED_LNBW", default_on=True, cap=_cap("fused_ln_bw"))


def orb_fused_silu_bw() -> bool:
    """Use ``fused_gate`` for Orb's edge-MLP SiLU VJP when available.

    This replaces six DRAM-backed elementwise programs with one fused device program. It is
    profitable for the edge-sized tensors and defaults on in the source-ttnn build; stock wheels
    keep the ordinary ttnn path. ``TT_ATOM_ORB_FUSED_SILU_BW=0/1`` overrides.
    """
    return _flag("TT_ATOM_ORB_FUSED_SILU_BW", default_on=True, cap=_cap("fused_gate"))


def uma_fused_gate() -> bool:
    """Use ``fused_gate`` for UMA's gate fwd/bw column-split glue.

    Replaces the slice+silu+slice+multiply+concat chain with one device launch. Default OFF because
    it is not bit-identical to the host path (force PCC 0.99996 when it landed in 1e81bef);
    ``TT_ATOM_FUSED_GATE=1`` opts in, honored only where the kernel is present.
    """
    return _flag("TT_ATOM_FUSED_GATE", default_on=False, cap=_cap("fused_gate"))


# Budgets (bytes) for a single L1-resident intermediate. The L1-residency perf wins (grid, so2,
# norm chains) keep intermediates on-chip, but L1 is small (~1.4 MB/bank x 130) and op circular
# buffers grow with problem size, so at large N/E they consume nearly all L1 and an L1-resident
# activation OOMs (or fails trace capture with "writes not supported"). Residency is gated
# per-tensor: L1 only when the estimated tile-padded byte size fits the relevant budget, else
# DRAM-interleaved (the pre-optimization path -- correct at any size, just no L1 speedup).
#
# Two budgets because the crossovers differ (empirically verified on Blackhole p150):
#   * SO2 edge tensors [E, nsph*Cin]: L1 fits at E<=2234 (N=128), fails at E=4834 (N=250).
#     12 MB -> edge cap ~2600 (see SO2Convolution.l1_max_edges).
#   * GRID/NORM node tensors: pass the TRUE tile-padded feature width (the 3D [N,nsph,C]/[N,npts,C]
#     tensors pad the coeff dim up to a tile: nsph 9->32, npts 42->64 -- a 1.5-3.5x blowup a naive
#     nsph*C estimate misses). Verified real-byte crossovers: grid L1 fits at N=432 (~7MB), fails
#     at N=686 (~11MB); norm fits at N=686 (~5.6MB), fails at N=1024 (~8.4MB). 8 MB covers both.
L1_RESIDENCY_BUDGET = 12_000_000        # SO(2) edge tensors [E, nsph*Cin] (flat, no coeff padding)
L1_NODE_BUDGET = 8_000_000              # grid / norm node tensors (pass tile-padded feature width)


def l1_if_fits(ttnn, rows, width, *, dtype_bytes=2, budget=L1_RESIDENCY_BUDGET):
    """Return an L1 memory config if a tile-padded ``[rows, width]`` tensor of ``dtype_bytes``
    fits the per-tensor L1 residency budget, else DRAM-interleaved. Guards the residency wins so
    large systems degrade gracefully to DRAM instead of OOMing the trace."""
    rp = ((rows + 31) // 32) * 32
    wp = ((width + 31) // 32) * 32
    return ttnn.L1_MEMORY_CONFIG if rp * wp * dtype_bytes <= budget else ttnn.DRAM_MEMORY_CONFIG


def compute_kernel_config():
    """The TT-Atom matmul/compute numerics policy."""
    import ttnn

    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def to_dev(t, device, dtype, layout=None):
    """Move a torch tensor onto the card. ``layout`` defaults to ``TILE_LAYOUT``, the layout every
    compute op here expects; pass ``ROW_MAJOR_LAYOUT`` for the operands that index rather than
    compute (gather indices, scatter offsets)."""
    import ttnn

    return ttnn.from_torch(t, dtype=dtype, layout=layout or ttnn.TILE_LAYOUT, device=device)


P300_SUBSYSTEMS = frozenset({"0x0044", "0x0045", "0x0046"})


def _tt_nodes() -> list[int]:
    from pathlib import Path

    return sorted(int(p.name) for p in Path("/dev/tenstorrent").glob("[0-9]*"))


def _is_p300(node: int) -> bool:
    try:
        sub = open(f"/sys/class/tenstorrent/tenstorrent!{node}/device/subsystem_device").read()
    except OSError:
        return False
    return sub.strip().lower() in P300_SUBSYSTEMS


def _mesh_descriptor(filename: str) -> str | None:
    """A fabric mesh-graph descriptor from the installed tt-metal (wheel or source checkout)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.find_spec("ttnn")
    if spec is None or not spec.submodule_search_locations:
        return None
    root = Path(next(iter(spec.submodule_search_locations)))
    roots = [root, *([Path(os.environ["TT_METAL_HOME"])] if os.environ.get("TT_METAL_HOME") else []),
             *root.parents[:2]]
    for r in roots:
        f = r / "tt_metal" / "fabric" / "mesh_graph_descriptors" / filename
        if f.is_file():
            return str(f)
    return None


def pin_one_chip(device_id: int) -> int:
    """Make ``device_id`` the only chip this process opens; return the id to open it by.

    With ``TT_VISIBLE_DEVICES`` unset, ttnn brings up every card on the host for a one-chip job,
    which TT_FATALs (or spins) on a multi-card box whose cards are not cabled as the mesh it
    derives. So an unpinned open on a multi-card host pins ``device_id`` first, as the
    ``--devices`` workers already do. Device ids here are UMD logical ids (``0..n-1``), which are
    not ``/dev/tenstorrent`` node numbers. The pin only takes effect before ttnn is imported; after
    that the id is left alone so ``open_device(2)`` still opens chip 2. A lone chip on an all-p300
    host is a custom topology and also needs the 1x1 mesh descriptor. A caller's own
    ``TT_VISIBLE_DEVICES`` or descriptor always wins.
    """
    nodes = _tt_nodes()
    if os.environ.get("TT_VISIBLE_DEVICES") is None and len(nodes) > 1 and "ttnn" not in sys.modules:
        if not 0 <= device_id < len(nodes):
            raise ValueError(f"device {device_id} not present; this host has {len(nodes)} chips")
        os.environ["TT_VISIBLE_DEVICES"] = str(device_id)
        device_id = 0
    visible = os.environ.get("TT_VISIBLE_DEVICES")
    n_open = len([v for v in visible.split(",") if v.strip()]) if visible else len(nodes)
    if (n_open == 1 and nodes and all(_is_p300(n) for n in nodes)
            and not os.environ.get("TT_MESH_GRAPH_DESC_PATH")):
        mgd = _mesh_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    return device_id


def guard_concat(ttnn) -> None:
    """Make ``ttnn.concat`` lift parts below rank 4 here, at their real rank-4 axis.

    ttnn lifts such parts itself but keys the program cache on the dim it was given, so
    ``[N, U]`` parts at dim 1 and ``[1, 1, N, U]`` parts at dim 1 share one entry and whichever
    spelling runs second in a process returns garbage (relative rms 1.4 against ``torch.cat``).
    Two rank-4 calls at different dims never share an entry. The lift is the view ttnn takes
    anyway, so the program and its output do not change.
    """
    if getattr(ttnn.concat, "_tt_atom_rank4", False):
        return
    raw = ttnn.concat

    def concat(tensors, dim=0, **kw):
        rank = len(tensors[0].shape)
        if rank >= 4:
            return raw(tensors, dim, **kw)
        out = raw([ttnn.unsqueeze_to_4D(t) for t in tensors], dim % rank + 4 - rank, **kw)
        return ttnn.reshape(out, tuple(out.shape)[4 - rank:])

    concat._tt_atom_rank4 = True
    ttnn.concat = concat


def open_device(device_id: int = 0, *, l1_small_size: int = 0, trace_region_size: int = 0):
    """Open a single Tenstorrent device with the program cache enabled.

    The program cache is what makes warm calls cheap (kernels are compiled once); device
    residency + trace capture build on top of it.
    """
    device_id = pin_one_chip(device_id)
    import ttnn

    guard_concat(ttnn)
    dev = ttnn.open_device(
        device_id=device_id,
        l1_small_size=l1_small_size,
        trace_region_size=trace_region_size,
    )
    dev.enable_program_cache()
    return dev


_CACHE_SIGNATURE: dict[int, object] = device_cache()


def program_cache_for(dev, signature) -> None:
    """Clear the program cache when ``dev`` is about to run a new input shape signature.

    ttnn 0.68.0 keys its program cache on a 64-bit shape hash with no equality check behind it
    (tt-metal #45821, fixed in ttnn 0.74.0), so two nearby shapes can share an entry and the
    second runs a program compiled for the first: wrong numbers, sometimes a hung chip. Clearing
    on a signature change keeps warm repeats of one shape warm; a new shape falls back to the
    on-disk kernel cache. The device is synchronized first because queued work may still need the old programs.
    """
    if _CACHE_SIGNATURE.get(id(dev), signature) != signature:
        import ttnn

        ttnn.synchronize_device(dev)
        dev.disable_and_clear_program_cache()
        dev.enable_program_cache()
    _CACHE_SIGNATURE[id(dev)] = signature


@contextmanager
def device(device_id: int = 0, **kwargs):
    """Context manager that opens a device and guarantees it is closed."""
    import ttnn

    dev = open_device(device_id, **kwargs)
    try:
        yield dev
    finally:
        close_device(dev)
